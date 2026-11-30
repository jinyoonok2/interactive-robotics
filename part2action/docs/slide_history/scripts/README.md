# Shared presentation helpers

Dated slide documents, slide media and one-off slide scripts were moved out of
this repository on November 30, 2026. Meeting materials are now kept outside
the repository, one dated folder per meeting.

Only files that other code or documents here still use remain:

| File | Used by |
| --- | --- |
| `export_slide_tables.py` | `render(rows, fractions, output)` draws a table PNG; imported by `scripts/official_partinstruct/fixed_scenarios.py`, `scripts/compare_rollout_metrics.py` and `scripts/run_interaction_tolerance_pilot.py` |
| `media_bundle.py` | Preview and ZIP writer imported by `export_slide_tables.py` |
| `export_project_gif.py` | Renders the contact-marked expert demo GIF and metadata under `assets/part2action/` |

The diagrams in `../media/2026-11-10/` and `../media/2026-11-11/` stay because
the project README and research plan link to them. They are written by
`scripts/draw_visual_gt_pose_finetuning.py` and
`scripts/draw_grounded_visual_pose_v1.py`.

To regenerate the project demo GIF:

```bash
/p/part2action/envs/part2action_train/bin/python part2action/docs/slide_history/scripts/export_project_gif.py
```

The demo shows recorded expert behavior; it is not a learned-policy result.
