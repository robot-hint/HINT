"""Write annotated episode instructions into a trainable LeRobot dataset.

The instruction produced by ``annotate_peg_in_hole_prompts.py`` is written to
``tasks.jsonl`` and ``episodes.jsonl``.  Its task index is also written to every
action row in the corresponding episode parquet file.

Call from other code::

    writer = PromptToLeRobotWriter(dataset_root, annotations_path)
    plan = writer.write()

Or from the command line::

    python -m hint.dataset_export.tools.annotate_prompt_to_lerobot \
      --dataset-root /dataset/robot/real_world/piper/lerobot/peg_in_hole/peg_in_hole_v4_prompt
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


DEFAULT_DATASET_ROOT = Path(
    "/dataset/robot/real_world/piper/lerobot/peg_in_hole/peg_in_hole_v4_prompt"
)
DEFAULT_ANNOTATIONS_RELPATH = Path("meta") / "episode_prompts.jsonl"
DEFAULT_FRAME_INSTRUCTIONS_RELPATH = Path("meta") / "frame_instructions"


class ConversionError(RuntimeError):
    pass


@dataclass(frozen=True)
class ConversionPlan:
    episode_rows: list[dict[str, Any]]
    task_rows: list[dict[str, Any]]
    task_index_by_episode: dict[int, int]
    parquet_by_episode: dict[int, Path]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    text = "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in rows
    )
    path.write_text(text, encoding="utf-8")


class PromptToLeRobotWriter:
    """Copy sidecar episode instructions into LeRobot metadata and parquet."""

    def __init__(
        self,
        dataset_root: str | Path,
        annotations_path: str | Path | None = None,
        *,
        instruction_field: str = "instruction",
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.annotations_path = (
            Path(annotations_path)
            if annotations_path is not None
            else self.dataset_root / DEFAULT_ANNOTATIONS_RELPATH
        )
        self.instruction_field = instruction_field

    def build_plan(self) -> ConversionPlan:
        episodes_path = self.dataset_root / "meta" / "episodes.jsonl"
        episodes = {
            int(row["episode_index"]): row for row in _read_jsonl(episodes_path)
        }
        annotations = {
            int(row["episode_index"]): str(row[self.instruction_field]).strip()
            for row in _read_jsonl(self.annotations_path)
        }
        if episodes.keys() != annotations.keys():
            raise ConversionError(
                "episode_prompts.jsonl must cover the dataset exactly"
            )

        task_index_by_instruction: dict[str, int] = {}
        task_index_by_episode: dict[int, int] = {}
        episode_rows: list[dict[str, Any]] = []

        for episode_index in sorted(episodes):
            instruction = annotations[episode_index]
            task_index = task_index_by_instruction.setdefault(
                instruction, len(task_index_by_instruction)
            )
            task_index_by_episode[episode_index] = task_index
            episode_row = dict(episodes[episode_index])
            episode_row["tasks"] = [instruction]
            episode_rows.append(episode_row)

        task_rows = [
            {"task_index": task_index, "task": instruction}
            for instruction, task_index in task_index_by_instruction.items()
        ]
        parquet_by_episode = {
            int(path.stem.removeprefix("episode_")): path
            for path in self.dataset_root.glob("data/chunk-*/episode_*.parquet")
        }
        return ConversionPlan(
            episode_rows,
            task_rows,
            task_index_by_episode,
            parquet_by_episode,
        )

    def apply_plan(self, plan: ConversionPlan) -> None:
        for episode_index, task_index in plan.task_index_by_episode.items():
            self._update_episode_parquet(
                plan.parquet_by_episode[episode_index], task_index
            )

        meta = self.dataset_root / "meta"
        _write_jsonl(meta / "episodes.jsonl", plan.episode_rows)
        _write_jsonl(meta / "tasks.jsonl", plan.task_rows)

        info_path = meta / "info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        info["total_tasks"] = len(plan.task_rows)
        info_path.write_text(
            json.dumps(info, ensure_ascii=False, indent=4) + "\n",
            encoding="utf-8",
        )

    def write(self, *, dry_run: bool = False) -> ConversionPlan:
        """Build the conversion plan and optionally apply it.

        Raises:
            ConversionError: sidecar does not cover every episode.
        """
        plan = self.build_plan()
        if not dry_run:
            self.apply_plan(plan)
        return plan

    def try_write(self, *, dry_run: bool = False) -> ConversionPlan | None:
        """Like :meth:`write`, but return ``None`` when coverage is incomplete."""
        try:
            return self.write(dry_run=dry_run)
        except ConversionError:
            return None

    def format_result(self, plan: ConversionPlan, *, mode: str) -> str:
        header = (
            f"[ok] {mode}: episodes={len(plan.episode_rows)}, "
            f"tasks={len(plan.task_rows)}"
        )
        lines = [header]
        lines.extend(
            f"  {row['task_index']}: {row['task']}" for row in plan.task_rows
        )
        return "\n".join(lines)

    @staticmethod
    def _update_episode_parquet(path: Path, task_index: int) -> None:
        _write_episode_task_indices(path, [task_index] * _parquet_row_count(path))


def _parquet_row_count(path: Path) -> int:
    import pyarrow.parquet as pq

    return int(pq.ParquetFile(path).metadata.num_rows)


def _write_episode_task_indices(path: Path, task_indices: Sequence[int]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    if table.num_rows != len(task_indices):
        raise ConversionError(
            f"{path.name}: sidecar frames={len(task_indices)} parquet_rows={table.num_rows}"
        )
    values = pa.array(list(task_indices), type=pa.int64())
    column_index = table.schema.get_field_index("task_index")
    if column_index < 0:
        table = table.append_column("task_index", values)
    else:
        field = table.schema.field(column_index)
        table = table.set_column(
            column_index, field, pa.array(list(task_indices), type=field.type)
        )
    temp_path = path.with_suffix(".parquet.tmp")
    pq.write_table(table, temp_path, compression="snappy")
    temp_path.replace(path)


def carry_forward_instructions(prompts: Sequence[str]) -> list[str]:
    """Replace empty frames with the previous non-empty instruction."""
    filled: list[str] = []
    last = ""
    for prompt in prompts:
        text = " ".join(str(prompt or "").split())
        if text:
            last = text
        filled.append(last)
    return filled


def frame_instruction_sidecar_path(
    dataset_root: str | Path, episode_name: str
) -> Path:
    return Path(dataset_root) / DEFAULT_FRAME_INSTRUCTIONS_RELPATH / f"{episode_name}.jsonl"


def write_frame_instruction_sidecar(path: Path, instructions: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_jsonl(
        path,
        [{"frame_index": index, "task": task} for index, task in enumerate(instructions)],
    )


def read_frame_instruction_sidecar(path: Path) -> list[str]:
    rows = _read_jsonl(path)
    ordered = sorted(rows, key=lambda row: int(row["frame_index"]))
    return [str(row.get("task") or "") for row in ordered]


@dataclass(frozen=True)
class FrameTaskPlan:
    episode_rows: list[dict[str, Any]]
    task_rows: list[dict[str, Any]]
    task_indices_by_episode: dict[int, list[int]]
    parquet_by_episode: dict[int, Path]


class FrameTaskWriter:
    """Write per-frame policy instructions into LeRobot task metadata."""

    def __init__(
        self,
        dataset_root: str | Path,
        sidecar_dir: str | Path | None = None,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.sidecar_dir = (
            Path(sidecar_dir)
            if sidecar_dir is not None
            else self.dataset_root / DEFAULT_FRAME_INSTRUCTIONS_RELPATH
        )

    def _sidecar_episodes(self) -> dict[int, list[str]]:
        sidecars: dict[int, list[str]] = {}
        if not self.sidecar_dir.is_dir():
            return sidecars
        for path in sorted(self.sidecar_dir.glob("episode_*.jsonl")):
            episode_index = int(path.stem.removeprefix("episode_"))
            sidecars[episode_index] = read_frame_instruction_sidecar(path)
        return sidecars

    def build_plan(self) -> FrameTaskPlan:
        episodes_path = self.dataset_root / "meta" / "episodes.jsonl"
        episodes = {
            int(row["episode_index"]): row for row in _read_jsonl(episodes_path)
        }
        sidecars = self._sidecar_episodes()
        if not sidecars:
            raise ConversionError("no frame instruction sidecars")

        full_cover = set(episodes) == set(sidecars)
        task_index_by_instruction: dict[str, int] = {}
        if not full_cover:
            tasks_path = self.dataset_root / "meta" / "tasks.jsonl"
            if tasks_path.is_file():
                for row in _read_jsonl(tasks_path):
                    task_index_by_instruction[str(row["task"])] = int(row["task_index"])

        def _assign(phrase: str) -> int:
            if phrase not in task_index_by_instruction:
                task_index_by_instruction[phrase] = (
                    max(task_index_by_instruction.values(), default=-1) + 1
                )
            return task_index_by_instruction[phrase]

        if full_cover:
            task_index_by_instruction.clear()
            for episode_index in sorted(sidecars):
                for phrase in sidecars[episode_index]:
                    if phrase:
                        _assign(phrase)

        task_indices_by_episode: dict[int, list[int]] = {}
        episode_rows: list[dict[str, Any]] = []
        for episode_index in sorted(episodes):
            episode_row = dict(episodes[episode_index])
            if episode_index in sidecars:
                phrases = sidecars[episode_index]
                if any(not phrase for phrase in phrases):
                    raise ConversionError(
                        f"episode_{episode_index:06d} has empty frame instructions"
                    )
                indices = [_assign(phrase) for phrase in phrases]
                unique_tasks: list[str] = []
                seen: set[str] = set()
                for phrase in phrases:
                    if phrase not in seen:
                        seen.add(phrase)
                        unique_tasks.append(phrase)
                task_indices_by_episode[episode_index] = indices
                episode_row["tasks"] = unique_tasks
            episode_rows.append(episode_row)

        by_index = {index: task for task, index in task_index_by_instruction.items()}
        task_rows = [
            {"task_index": index, "task": by_index[index]}
            for index in sorted(by_index)
        ]
        parquet_by_episode = {
            int(path.stem.removeprefix("episode_")): path
            for path in self.dataset_root.glob("data/chunk-*/episode_*.parquet")
        }
        return FrameTaskPlan(
            episode_rows,
            task_rows,
            task_indices_by_episode,
            parquet_by_episode,
        )

    def apply_plan(self, plan: FrameTaskPlan) -> None:
        for episode_index, task_indices in plan.task_indices_by_episode.items():
            parquet_path = plan.parquet_by_episode.get(episode_index)
            if parquet_path is None:
                raise ConversionError(
                    f"missing parquet for episode_{episode_index:06d}"
                )
            _write_episode_task_indices(parquet_path, task_indices)

        meta = self.dataset_root / "meta"
        _write_jsonl(meta / "episodes.jsonl", plan.episode_rows)
        _write_jsonl(meta / "tasks.jsonl", plan.task_rows)
        info_path = meta / "info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        info["total_tasks"] = len(plan.task_rows)
        info_path.write_text(
            json.dumps(info, ensure_ascii=False, indent=4) + "\n",
            encoding="utf-8",
        )

    def write(self, *, dry_run: bool = False) -> FrameTaskPlan:
        plan = self.build_plan()
        if not dry_run:
            self.apply_plan(plan)
        return plan

    def try_write(self, *, dry_run: bool = False) -> FrameTaskPlan | None:
        if not any(self.sidecar_dir.glob("episode_*.jsonl")):
            return None
        return self.write(dry_run=dry_run)

    def format_result(self, plan: FrameTaskPlan, *, mode: str) -> str:
        header = (
            f"[ok] {mode}: episodes={len(plan.task_indices_by_episode)}, "
            f"tasks={len(plan.task_rows)}"
        )
        lines = [header]
        lines.extend(
            f"  {row['task_index']}: {row['task']}" for row in plan.task_rows
        )
        return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument(
        "--annotations",
        default=None,
        help=f"Default: <dataset-root>/{DEFAULT_ANNOTATIONS_RELPATH.as_posix()}",
    )
    parser.add_argument("--instruction-field", default="instruction")
    parser.add_argument(
        "--frame-instructions",
        default=None,
        help=(
            "Directory of per-frame episode_*.jsonl sidecars. When set, write "
            "per-row task_index instead of one instruction per episode."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.frame_instructions:
        writer = FrameTaskWriter(args.dataset_root, args.frame_instructions)
        plan = writer.write(dry_run=args.dry_run)
        mode = "dry-run" if args.dry_run else "updated"
        print(writer.format_result(plan, mode=mode))
        return
    writer = PromptToLeRobotWriter(
        args.dataset_root,
        args.annotations,
        instruction_field=args.instruction_field,
    )
    plan = writer.write(dry_run=args.dry_run)
    mode = "dry-run" if args.dry_run else "updated"
    print(writer.format_result(plan, mode=mode))


if __name__ == "__main__":
    main()
