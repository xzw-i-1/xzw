from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"


@dataclass
class Task:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    description: str = ""
    status: TaskStatus = TaskStatus.PENDING
    dependencies: list[str] = field(default_factory=list)
    subtasks: list[Task] = field(default_factory=list)
    result: str | None = None
    error: str | None = None
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def mark_completed(self, result: str | None = None) -> None:
        self.status = TaskStatus.COMPLETED
        self.result = result
        self.updated_at = datetime.now()

    def mark_failed(self, error: str) -> None:
        self.status = TaskStatus.FAILED
        self.error = error
        self.updated_at = datetime.now()

    def mark_in_progress(self) -> None:
        self.status = TaskStatus.IN_PROGRESS
        self.updated_at = datetime.now()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "status": self.status.value,
            "dependencies": self.dependencies,
            "subtasks": [st.to_dict() for st in self.subtasks],
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "metadata": self.metadata,
        }


class Planner:
    def __init__(self) -> None:
        self._tasks: dict[str, Task] = {}
        self._current_task_id: str | None = None

    @property
    def tasks(self) -> dict[str, Task]:
        return dict(self._tasks)

    @property
    def current_task(self) -> Task | None:
        if self._current_task_id:
            return self._tasks.get(self._current_task_id)
        return None

    def create_task(
        self,
        description: str,
        dependencies: list[str] | None = None,
        parent_id: str | None = None,
    ) -> Task:
        task = Task(
            description=description,
            dependencies=dependencies or [],
        )
        self._tasks[task.id] = task
        if parent_id and parent_id in self._tasks:
            self._tasks[parent_id].subtasks.append(task)
        logger.info("Created task: %s - %s", task.id, description[:60])
        return task

    def decompose(self, goal: str, llm_response: str | None = None) -> list[Task]:
        tasks = []
        lines = (llm_response or goal).strip().split("\n")
        step_num = 0
        prev_task_id: str | None = None
        for line in lines:
            line = line.strip()
            if not line or line.startswith(("#", "//", "思考", "Thought", "Result")):
                continue
            step_num += 1
            task = self.create_task(
                description=line,
                dependencies=[prev_task_id] if prev_task_id else None,
            )
            tasks.append(task)
            prev_task_id = task.id
        if not tasks:
            task = self.create_task(description=goal)
            tasks.append(task)
        return tasks

    def get_plan_context(self) -> str:
        if not self._tasks:
            return "No tasks planned."
        lines = ["Current Plan:"]
        for task in sorted(self._tasks.values(), key=lambda t: t.created_at):
            dep_info = f" [depends on: {', '.join(task.dependencies)}]" if task.dependencies else ""
            status_icon = {
                TaskStatus.PENDING: "[ ]",
                TaskStatus.IN_PROGRESS: "[>]",
                TaskStatus.COMPLETED: "[x]",
                TaskStatus.FAILED: "[!]",
                TaskStatus.BLOCKED: "[~]",
                TaskStatus.SKIPPED: "[-]",
            }.get(task.status, "[?]")
            lines.append(f"  {status_icon} {task.id}: {task.description}{dep_info}")
            if task.subtasks:
                for st in task.subtasks:
                    lines.append(f"      {status_icon} {st.description}")
            if task.result:
                lines.append(f"      Result: {task.result[:100]}")
        return "\n".join(lines)

    def get_ready_tasks(self) -> list[Task]:
        ready = []
        for task in self._tasks.values():
            if task.status != TaskStatus.PENDING:
                continue
            deps_met = all(
                self._tasks.get(dep_id, Task()).status == TaskStatus.COMPLETED
                for dep_id in task.dependencies
            )
            if deps_met:
                ready.append(task)
        return ready

    def update_task_status(self, task_id: str, status: TaskStatus, **kwargs: Any) -> None:
        task = self._tasks.get(task_id)
        if not task:
            raise KeyError(f"Task {task_id} not found")
        task.status = status
        task.updated_at = datetime.now()
        for key, val in kwargs.items():
            if hasattr(task, key):
                setattr(task, key, val)

    def get_progress(self) -> dict[str, Any]:
        if not self._tasks:
            return {"total": 0, "completed": 0, "failed": 0, "percentage": 0}
        total = len(self._tasks)
        completed = sum(1 for t in self._tasks.values() if t.status == TaskStatus.COMPLETED)
        failed = sum(1 for t in self._tasks.values() if t.status == TaskStatus.FAILED)
        return {
            "total": total,
            "completed": completed,
            "failed": failed,
            "percentage": round(completed / total * 100, 1) if total > 0 else 0,
        }

    def reset(self) -> None:
        self._tasks.clear()
        self._current_task_id = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tasks": [t.to_dict() for t in self._tasks.values()],
            "current_task_id": self._current_task_id,
            "progress": self.get_progress(),
        }
