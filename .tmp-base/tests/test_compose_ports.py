"""No two services of the stack may claim the same port of the host."""
import re
from collections import defaultdict
from pathlib import Path

import yaml

COMPOSE = Path(__file__).resolve().parents[1] / "docker-compose.yml"


def _host_port(entry) -> str:
    text = re.sub(r"\$\{[^}]*\}", "x", str(entry.get("published") if isinstance(entry, dict) else entry))
    parts = text.split("/")[0].split(":")
    return parts[-2] if len(parts) > 1 else parts[0]


def test_every_published_port_is_one_services_own():
    services = yaml.safe_load(COMPOSE.read_text())["services"]
    users = defaultdict(set)
    for name, service in services.items():
        for entry in service.get("ports") or []:
            users[_host_port(entry)].add(name)
    assert {port: sorted(names) for port, names in users.items() if len(names) > 1} == {}
