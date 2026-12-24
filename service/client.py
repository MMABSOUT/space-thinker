import argparse
import json
from typing import Any, Dict, List

import requests


class RobotTaskClient:
    """Client for interacting with the Robot Reasoning API."""

    def __init__(self, base_url: str, timeout: float = 120.0):
        """
        Initialize the client.

        Args:
            base_url: The base URL of the API server (e.g., "http://localhost:8000").
            timeout: Default request timeout in seconds.
        """
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def health_check(self) -> Dict[str, Any]:
        """Check the health of the API server."""
        url = f"{self.base_url}/health"
        response = self.session.get(url, timeout=min(self.timeout, 15.0))
        response.raise_for_status()
        return response.json()

    def send_task(
        self,
        instruction: str,
        objects: List[Dict[str, List[int]]],
    ) -> Dict[str, Any]:
        """
        Send a robot task to the API and get the response.

        Args:
            instruction: The task instruction.
            objects: A list of dictionaries mapping "color-type" names to [x, y, z] coordinates.

        Returns:
            A dictionary containing 'actions' (list of action arrays) and 'raw_output'.
        """
        url = f"{self.base_url}/robot/task"
        payload = {
            "instruction": instruction,
            "objects": objects,
        }
        response = self.session.post(url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def close(self) -> None:
        """Close the underlying HTTP session."""
        self.session.close()

    def __enter__(self) -> "RobotTaskClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


DEFAULT_OBJECTS = [
    {"red-cube": [51, 43, 17]},
    {"black-cube": [44, 58, 17]},
    {"purple-cube": [74, 59, 17]},
    {"green-cube": [65, 82, 17]},
]


def example_usage(base_url: str = "http://localhost:8000") -> None:
    """Demonstrate how to use the RobotTaskClient."""
    with RobotTaskClient(base_url=base_url) as client:
        try:
            health = client.health_check()
            print(f"Health Check: {health}")
        except requests.exceptions.RequestException as exc:
            print(f"Health Check Failed: {exc}")
            return

        instruction = "Stack the black cube on top of the red cube"
        try:
            response = client.send_task(instruction, DEFAULT_OBJECTS)
            print(
                f"\nTask Response:\nActions: {response['actions']}\n"
                f"Raw Output:\n{response['raw_output']}"
            )
        except requests.exceptions.RequestException as exc:
            print(f"Task Failed: {exc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Robot Reasoning API example client")
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8000",
        help="Base URL of the API server",
    )
    parser.add_argument(
        "--instruction",
        type=str,
        default=None,
        help="Custom task instruction (uses example task if omitted)",
    )
    parser.add_argument(
        "--objects",
        type=str,
        default=None,
        help="JSON list of objects (uses example scene if omitted)",
    )
    args = parser.parse_args()

    if args.instruction is None and args.objects is None:
        example_usage(base_url=args.url)
    else:
        objects = json.loads(args.objects) if args.objects else DEFAULT_OBJECTS
        instruction = args.instruction or "Stack the black cube on top of the red cube"
        with RobotTaskClient(base_url=args.url) as client:
            print(json.dumps(client.send_task(instruction, objects), indent=2))
