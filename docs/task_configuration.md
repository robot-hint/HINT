# Configure a task

For an existing task, select a [data preset](data.md#reference-configs) or [inference preset](deploy.md#inference-presets). For a new pick-and-place task, copy the [toy sorting template](../configs/tasks/_template.yaml).

```bash
cp configs/tasks/_template.yaml configs/tasks/my_task.yaml
```

Match `name` to the filename stem and set `task.name: my_task` in both presets. Keep model paths in the agent or runtime YAML.

## Goal and policy instructions

Use `instruction` for the episode goal. Keep `policy.pick` and `policy.place` close to the wording in the demonstrations. Use the same object and destination names across prompts.

```yaml
instruction: Put each loose toy in the destination container.
policy:
  pick: "pick up the {label}"
  place: "place {label} to the {placement}"
```

## Slow prompts

| Pipeline | Fields to edit |
| --- | --- |
| Qwen scene detection | Define objects and destinations in `slow.qwen.scene`. Set their order and category mapping in `context`. |
| Astra or joint Qwen planning | Use `slow.astra.plan` for ordering and naming, `ground` for box coverage and `review` for the visible outcome of a transfer. |

For [two bowls](../configs/tasks/fruit_vegetable_bowl.yaml), define left and right in the global view and keep the assignment across camera changes. For [spelling](../configs/tasks/letter.yaml), assign a separate block and slot to each repeated letter.

## Fast VLM actions

The [shared monitor](../configs/agent/fast/vlm/monitor.yaml) defines pick, place, insert and push. Override only what changes. [Insertion](../configs/tasks/peg_in_hole.yaml) sets `fast.vlm.place_action: insert`. Spelling waits for the arm to withdraw after release.

```yaml
fast:
  vlm:
    actions:
      place:
        completion: release_and_retreat
        success: letter released in the assigned slot and arm withdrawn from the board
```

[Check one episode](data.md#validate-an-export) before exporting the full dataset. A camera switch should preserve the pick instruction. After a successful grasp, the target should move to the destination.
