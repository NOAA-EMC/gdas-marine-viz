from jinja2 import Template
import argparse
import subprocess
from datetime import datetime, timedelta
import yaml
import sys
import copy
import os


def render_html(template_name, output_html, context):
    # Exit if the template file does not exist
    if not os.path.exists(template_name):
        print(f"Template file {template_name} does not exist.")
        return
    # Read the Jinja2 template file
    with open(template_name, 'r') as file:
        template_content = file.read()

    # Create a Jinja2 template object
    template = Template(template_content)

    # Render the template with custom values
    rendered_html = template.render(**context)

    # Write the rendered script to the output file
    with open(output_html, 'w') as file:
        file.write(rendered_html)


def iterate_pdy_range(start_pdy, end_pdy):
    """Generate a range of dates in YYYYMMDD format."""
    start_date = datetime.strptime(start_pdy, "%Y%m%d")
    end_date = datetime.strptime(end_pdy, "%Y%m%d")
    current_date = start_date

    while current_date <= end_date:
        yield current_date.strftime("%Y%m%d")
        current_date += timedelta(days=1)


def generate_jobcard(template_path, output_path, context):
    # Read the Jinja2 template file
    with open(template_path, 'r') as file:
        template_content = file.read()

    # Create a Jinja2 template object
    print(f"-------------- {template_content}")
    template = Template(template_content)

    # Render the template with custom values
    rendered_script = template.render(**context)

    # Write the rendered script to the output file
    with open(output_path, 'w') as file:
        file.write(rendered_script)

    print(f"Bash script generated at: {output_path}")


def report_failures(pslot, failures, total, tail_lines=10):
    """Print a summary of failed cycle jobs, with the end of each job's log."""
    out = sys.stderr
    banner = f"!!!!! {pslot}: {len(failures)} of {total} cycle job(s) FAILED !!!!!"
    print(banner, file=out)
    for cycle, jobcard, log, reason in failures:
        if log is None:
            print(f"  FAILED cycle {cycle} ({reason})", file=out)
            continue
        log_path = os.path.abspath(log)
        print(f"  FAILED cycle {cycle} ({reason}); log: {log_path}", file=out)
        try:
            with open(log_path, errors='replace') as stream:
                lines = stream.read().splitlines()[-tail_lines:]
        except OSError as exc:
            print(f"    (could not read log: {exc})", file=out)
            continue
        for line in lines:
            print(f"    | {line}", file=out)
    print("!" * len(banner), file=out, flush=True)


# Example usage
if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("config_file")
    parser.add_argument("--after-cycle", help="Submit only cycles after YYYYMMDDHH")
    parser.add_argument("--through-cycle", help="Submit only cycles through YYYYMMDDHH")
    parser.add_argument("--wait", action="store_true", help="Wait for all plotting jobs")
    parser.add_argument("--job-name", help="Override the Slurm job name")
    parser.add_argument("--sbatch", default="sbatch", help="sbatch executable")
    parser.add_argument("--site-script",
                        default=os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                                             'display_diags', 'update_site.py'),
                        help="gallery update script run on vrfyout once --wait jobs finish")
    args = parser.parse_args()
    if bool(args.after_cycle) != bool(args.through_cycle):
        parser.error("--after-cycle and --through-cycle must be used together")
    if args.after_cycle:
        for value in (args.after_cycle, args.through_cycle):
            if len(value) != 10 or not value.isdigit():
                parser.error("cycle bounds must be YYYYMMDDHH")
            datetime.strptime(value, "%Y%m%d%H")
        if args.after_cycle > args.through_cycle:
            parser.error("--after-cycle must not be later than --through-cycle")
    config_file = args.config_file

    # Read the YAML template from the file
    with open(config_file, "r") as file:
        yaml_template = file.read()

    # Load the template YAML as a dictionary
    template_dict = yaml.safe_load(yaml_template)

    # Render the template with Jinja2
    template = Template(yaml_template)
    config = yaml.safe_load(template.render(pslot=template_dict["pslot"]))
    if args.after_cycle:
        config['start_pdy'] = min(str(config['start_pdy']), args.after_cycle[:8])
        config['end_pdy'] = max(str(config['end_pdy']), args.through_cycle[:8])

    # Iterate over the date range
    processes = []
    failures = []
    for pdy in iterate_pdy_range(config['start_pdy'], config['end_pdy']):
        context = copy.deepcopy(config)
        for cyc in config["cycs"]:
            if args.after_cycle and not (args.after_cycle < pdy + str(cyc) <= args.through_cycle):
                continue
            # Update the cycle's date
            context.update({"pdy": pdy, "cyc": cyc})

            # Prepare the job card
            template_jobcard = os.path.join(context['homegdasmarineviz'],
                                            'templates', 'vrfy_jobcard.sh.j2')
            jobcard_name = f"vrfy_jobcard.{context['pslot']}.{context['pdy']}.{context['cyc']}"
            jobcard = jobcard_name + ".sh"
            os.system("rm -rf " + jobcard_name + ".log")    # deletes old log file
            generate_jobcard(template_jobcard, jobcard, context)

            # Submit the plotting job
            command = [args.sbatch]
            if args.wait:
                command.append("--wait")
            if args.job_name:
                command.append("--job-name=" + args.job_name)
            command.append(jobcard)
            cycle = pdy + str(cyc)
            try:
                processes.append((cycle, jobcard, jobcard_name + ".log",
                                  subprocess.Popen(command)))
            except OSError as exc:
                print(f"Failed to submit {jobcard}: {exc}", file=sys.stderr)
                failures.append((cycle, jobcard, None, f"submission failed: {exc}"))

    for cycle, jobcard, log, process in processes:
        if process.wait():
            print(f"Job {jobcard} failed with exit code {process.returncode}", file=sys.stderr)
            failures.append((cycle, jobcard, log, f"exit code {process.returncode}"))

    # Copy the stylesheets used by the gallery page that update_site.py writes
    srcdir = os.path.join(context['homegdasmarineviz'], 'static', 'css')
    dstdir = context['vrfyout']
    os.makedirs(dstdir, exist_ok=True)
    subprocess.run(f"cp -r {srcdir}/* {dstdir}/", shell=True)

    # Once the plotting jobs have finished, rebuild the gallery (index.html) from
    # whatever plots exist, even if some cycles failed, so one bad cycle does not
    # hide the rest.
    site_failed = False
    if args.wait:
        sys.stdout.flush()
        site = subprocess.run([sys.executable, os.path.abspath(args.site_script), dstdir])
        if site.returncode:
            print(f"Gallery update failed with exit code {site.returncode}", file=sys.stderr)
            site_failed = True
    else:
        print(f"Plotting jobs submitted; once they finish, run "
              f"{os.path.abspath(args.site_script)} {dstdir} to update the gallery.")

    if failures:
        report_failures(context['pslot'], failures, len(processes) + sum(
            1 for failure in failures if failure[2] is None))
    if failures or site_failed:
        sys.exit(1)
