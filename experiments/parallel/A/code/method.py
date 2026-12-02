"""Choose one cached second reference using spatially distributed support."""

import torch


class CoveragePolicy:
    uses_grid = True

    def __init__(self, config):
        self.config = config
        if config["descriptor_grid"] != 4:
            raise ValueError("Spatial support expects a 4-by-4 descriptor grid")

    def step(self, ctx):
        official = ctx.reference_ids[1]
        candidates = sorted({
            index for index in ctx.eligible_ids
            if index != official and index in ctx.history_grids
        })
        if official not in ctx.history_grids or not candidates:
            return ctx.decode(), {
                "selected_second_id": official,
                "reason": "missing_candidate_or_official_grid",
                "candidates": [],
            }
        current = ctx.grid
        if current is None or current.shape[:2] != (4, 4):
            raise ValueError("Expected a current 4-by-4 normalized descriptor grid")

        grids = torch.stack([ctx.history_grids[index] for index in candidates])
        similarities = (grids * current).sum(dim=-1)
        gains = similarities - (ctx.history_grids[official] * current).sum(dim=-1)
        settings = self.config
        support = (
            (similarities >= settings["min_cell_similarity"])
            & (gains >= settings["min_cell_advantage"])
        )
        # Axes are candidate, quadrant row, cell row, quadrant column, cell column.
        quadrant_cells = support.reshape(-1, 2, 2, 2, 2).sum(dim=(2, 4)).flatten(1)
        support_count = quadrant_cells.sum(dim=1)
        quadrant_count = (quadrant_cells >= settings["min_quadrant_cells"]).sum(dim=1)
        median_gain = gains.flatten(1).median(dim=1).values
        statistics = torch.cat((
            quadrant_cells,
            support_count[:, None],
            quadrant_count[:, None],
            median_gain[:, None],
        ), dim=1).cpu().tolist()

        audited = []
        for reference, stats in zip(candidates, statistics, strict=True):
            cells = int(stats[4])
            quadrants = int(stats[5])
            advantage = float(stats[6])
            passes = (
                cells >= settings["min_support_cells"]
                and quadrants >= settings["min_support_quadrants"]
                and advantage >= settings["min_median_advantage"]
            )
            audited.append({
                "frame_id": reference,
                "support_cells_by_quadrant": [int(value) for value in stats[:4]],
                "support_cells": cells,
                "support_quadrants": quadrants,
                "median_advantage": advantage,
                "passes": passes,
            })
        qualified = [candidate for candidate in audited if candidate["passes"]]
        if not qualified:
            return ctx.decode(), {
                "selected_second_id": official,
                "reason": "insufficient_distributed_support",
                "candidates": audited,
            }

        best = max(qualified, key=lambda item: (
            item["support_quadrants"], item["support_cells"],
            item["median_advantage"], -item["frame_id"],
        ))
        selected = best["frame_id"]
        return ctx.decode(second_id=selected), {
            "selected_second_id": selected,
            "reason": "distributed_support",
            "candidates": audited,
        }


def build_policy(config):
    return CoveragePolicy(config)
