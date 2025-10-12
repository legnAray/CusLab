"""
Script to list all available environments in Ray Lab.

The script parses the environment registrations from __init__.py without importing Isaac Lab dependencies
and prints their details in a formatted table.
"""

import os
import re

from prettytable import PrettyTable


def parse_environment_registrations():
    """Parse task_registry.register() calls from __init__.py file."""
    init_file = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "CusLab", "envs", "__init__.py"
    )

    environments = []

    # Read the __init__.py file
    with open(init_file, "r") as f:
        content = f.read()

    # Find all task_registry.register() calls
    pattern = r'task_registry\.register\(\s*"([^"]+)"\s*,\s*([^,]+)\s*,\s*([^,]+)\s*,\s*([^,]+)\s*,\s*([^)]+)\s*\)'
    matches = re.findall(pattern, content)

    for match in matches:
        task_name = match[0].strip()
        env_class = match[1].strip()
        env_cfg = match[2].strip()
        rslrl_cfg = match[3].strip()
        cusrl_cfg = match[4].strip()

        environments.append(
            {"name": task_name, "class": env_class, "env_cfg": env_cfg, "rslrl_cfg": rslrl_cfg, "cusrl_cfg": cusrl_cfg}
        )

    return environments


def get_class_info(class_name):
    """Get formatted class name from import string."""
    # Handle different import formats
    if "." in class_name:
        return class_name.split(".")[-1]
    return class_name


def get_config_info(config_expr):
    """Get formatted config name from config expression."""
    # Handle different config formats like G1BaseEnvCfg(), None, etc.
    if "None" in config_expr:
        return "None"
    elif "(" in config_expr:
        # Extract class name before parentheses
        return config_expr.split("(")[0].strip()
    else:
        return config_expr.strip()


def main():
    """Print all environments registered in Ray Lab by parsing __init__.py."""

    try:
        # Parse environments from __init__.py
        environments = parse_environment_registrations()

        if not environments:
            print("No environments found in CusLab/envs/__init__.py")
            return

        # Create table for displaying environment information
        table = PrettyTable(["S. No.", "Task Name", "Environment Class", "Env Config", "RSLRL Config", "CUSRL Config"])
        table.title = "Available Environments in Ray Lab"

        # Set alignment of table columns
        table.align["Task Name"] = "l"
        table.align["Environment Class"] = "l"
        table.align["Env Config"] = "l"
        table.align["RSLRL Config"] = "l"
        table.align["CUSRL Config"] = "l"

        # Sort environments by name
        environments.sort(key=lambda x: x["name"])

        # Add environments to table
        for index, env in enumerate(environments):
            table.add_row(
                [
                    index + 1,
                    env["name"],
                    get_class_info(env["class"]),
                    get_config_info(env["env_cfg"]),
                    get_config_info(env["rslrl_cfg"]),
                    get_config_info(env["cusrl_cfg"]),
                ]
            )

        print(table)
        print(f"\nTotal environments: {len(environments)}")

    except Exception as e:
        print(f"Error parsing environment registrations: {e}")
        return


if __name__ == "__main__":
    main()
