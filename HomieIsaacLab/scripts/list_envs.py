"""List all HomieIsaacLab environments."""

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import gymnasium as gym
from prettytable import PrettyTable

import homieisaaclab  # noqa: F401


def main() -> None:
    table = PrettyTable(["S. No.", "Task Name", "Entry Point", "Config"])
    table.title = "Available HomieIsaacLab Environments"
    table.align["Task Name"] = "l"
    table.align["Entry Point"] = "l"
    table.align["Config"] = "l"

    idx = 0
    for spec in gym.registry.values():
        if "Homie-" in spec.id:
            table.add_row([idx + 1, spec.id, spec.entry_point, spec.kwargs.get("env_cfg_entry_point", "")])
            idx += 1
    print(table)


if __name__ == "__main__":
    main()
    simulation_app.close()
