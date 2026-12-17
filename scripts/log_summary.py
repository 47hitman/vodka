"""Summarize VODKA game logs for side-by-side A/B comparison.

Reads one or more game logs (the runner's stderr, ANSI colours allowed) and
prints one column per log: console, settings, render size, in-world frame
rate and frame times, card memory against its budget, streaming pressure and
the trend of RAM/VRAM over the session (a steady climb at one place hints at
a leak). "In world" starts at the first frame-rate report with more than
MIN_WORLD_DRAWS draws a frame, so loading screens and menus are left out.

    python scripts/log_summary.py seriesS.log seriesX.log
    python scripts/log_summary.py --json game.log
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from statistics import median

MIN_WORLD_DRAWS = 500
ANSI = re.compile(r"\x1b\[[0-9;]*m")
STAMP = re.compile(r"^(\d{4}-\d\d-\d\dT(\d\d):(\d\d):(\d\d(?:\.\d+)?))Z")
FPS = re.compile(
    r"larp_gpu::host: ([\d.]+) fps, ([\d.]+) ms/frame \(([\d.]+) ms preparing.*?; ([\d.]+) ms on the GPU.*?\), (\d+) draws/frame"
)
TIMES = re.compile(r"times between presents over (\d+) frames: .*?median ([\d.]+), 95th percentile ([\d.]+), 99th ([\d.]+), longest ([\d.]+)")
MEMORY = re.compile(r"card memory summary .*")
FIELD = re.compile(r"(\w+)=(-?\d+)")
PRESSURE = re.compile(r"streaming pressure: .*?level (\d) of 4")
HITCH = re.compile(r"hitch: frame interval exceeded")
CONSOLE = re.compile(r"^console\s+(.+)$")
SETTINGS = re.compile(r"^settings\s+\S+: \d+ of \d+ options set: (.*?)(?:; fixed by the environment: (.*))?$")
FEATURE = re.compile(r"DLSS: feature made render=(\d+x\d+) output=(\d+x\d+).*?preset=\"(\w+)\"")
MIP = re.compile(r"LARP_MIP_BIAS: (\S+?),.*?offset now (-?[\d.]+)")
POOL = re.compile(r"streamed memory: the native total pool stays (\d+) MB; category target (\d+) MB")
ESTIMATE = re.compile(r"configuration estimate config_fit=(\w+) est_gb=([\d.]+) budget_gb=([\d.]+)")


@dataclass
class Summary:
    path: str
    console: str = "?"
    settings: dict[str, str] = field(default_factory=dict)
    render: str = "?"
    output: str = "?"
    preset: str = "?"
    mip_bias: str = "off"
    native_pool_mb: int | None = None
    category_target_mb: int | None = None
    estimate: str = "?"
    world_seconds: float = 0.0
    fps: list[float] = field(default_factory=list)
    prep_ms: list[float] = field(default_factory=list)
    gpu_ms: list[float] = field(default_factory=list)
    draws: list[int] = field(default_factory=list)
    medians: list[float] = field(default_factory=list)
    p95: list[float] = field(default_factory=list)
    p99: list[float] = field(default_factory=list)
    memory: list[dict[str, int]] = field(default_factory=list)
    pressure_levels: list[int] = field(default_factory=list)
    hitches: int = 0


def seconds(match: re.Match[str]) -> float:
    return int(match.group(2)) * 3600 + int(match.group(3)) * 60 + float(match.group(4))


def parse(path: Path) -> Summary:
    s = Summary(path=path.name)
    world_start = None
    last = None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = ANSI.sub("", raw)
        stamp = STAMP.match(line)
        now = seconds(stamp) if stamp else last
        if stamp:
            last = now
        if m := CONSOLE.match(line):
            s.console = m.group(1).strip()
        elif m := SETTINGS.match(line):
            for part in (m.group(1) or "").split(", ") + (m.group(2) or "").split(", "):
                key, _, value = part.partition("=")
                if key:
                    s.settings[key.strip()] = value.split(" (")[0].strip()
        elif m := FEATURE.search(line):
            s.render, s.output, s.preset = m.groups()
        elif m := MIP.search(line):
            s.mip_bias = f"{m.group(1)} ({m.group(2)})"
        elif m := POOL.search(line):
            s.native_pool_mb, s.category_target_mb = int(m.group(1)), int(m.group(2))
        elif m := ESTIMATE.search(line):
            s.estimate = f"{m.group(1)} {m.group(2)}/{m.group(3)} GB"
        elif m := FPS.search(line):
            draws = int(m.group(5))
            if world_start is None and draws > MIN_WORLD_DRAWS:
                world_start = now
            if world_start is not None and draws > MIN_WORLD_DRAWS:
                s.fps.append(float(m.group(1)))
                s.prep_ms.append(float(m.group(3)))
                s.gpu_ms.append(float(m.group(4)))
                s.draws.append(draws)
                if now is not None:
                    s.world_seconds = now - world_start
        elif world_start is None:
            continue
        elif m := TIMES.search(line):
            s.medians.append(float(m.group(2)))
            s.p95.append(float(m.group(3)))
            s.p99.append(float(m.group(4)))
        elif MEMORY.search(line):
            s.memory.append({k: int(v) for k, v in FIELD.findall(line)})
        elif m := PRESSURE.search(line):
            s.pressure_levels.append(int(m.group(1)))
        elif HITCH.search(line):
            s.hitches += 1
    return s


def med(values: list[float] | list[int]) -> str:
    return f"{median(values):.1f}" if values else "-"


def trend(memory: list[dict[str, int]], key: str) -> str:
    values = [m[key] for m in memory if key in m]
    if len(values) < 2:
        return "-"
    return f"{values[0]} -> {values[-1]} (max {max(values)})"


def rows(s: Summary) -> dict[str, str]:
    over = [m.get("over_target_samples", 0) for m in s.memory]
    peak_card = max((m.get("card_mb", 0) for m in s.memory), default=0)
    budget = min((m["budget_mb"] for m in s.memory if "budget_mb" in m), default=0)
    st = s.settings
    return {
        "console": s.console,
        "output / render": f"{s.output} / {s.render}",
        "upscaler": f"{st.get('upscaler', '?')} {st.get('upscaler_mode', '')} preset {s.preset}",
        "frame gen / RR": f"{st.get('frame_generation', '?')} / {st.get('ray_reconstruction', '?')}",
        "mip bias": s.mip_bias,
        "advisor estimate": s.estimate,
        "streamed pool / target MB": f"{s.native_pool_mb} / {s.category_target_mb}",
        "in-world seconds": f"{s.world_seconds:.0f}",
        "fps median (min)": f"{med(s.fps)} ({min(s.fps):.1f})" if s.fps else "-",
        "frame ms median / p95 / p99": f"{med(s.medians)} / {med(s.p95)} / {med(s.p99)}",
        "prep ms / GPU wait ms": f"{med(s.prep_ms)} / {med(s.gpu_ms)}",
        "draws/frame median": med(s.draws),
        "hitches (>=65 ms)": str(s.hitches),
        "VRAM peak / min budget MB": f"{peak_card} / {budget}",
        "over-target samples (of 900)": f"{max(over, default=0)} max",
        "pressure max level": str(max(s.pressure_levels, default=0)),
        "ram_mb trend": trend(s.memory, "ram_mb"),
        "committed_mb trend": trend(s.memory, "committed_mb"),
        "card_mb trend": trend(s.memory, "card_mb"),
        "pipelines trend": trend(s.memory, "pipelines"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = parser.parse_args(argv)
    summaries = [parse(p) for p in args.logs]
    table = [rows(s) for s in summaries]
    if args.json:
        print(json.dumps({s.path: r for s, r in zip(summaries, table)}, indent=2))
        return 0
    labels = list(table[0])
    left = max(len(k) for k in labels)
    widths = [max(len(s.path), *(len(r[k]) for k in labels)) for s, r in zip(summaries, table)]
    print(" " * left + "  " + "  ".join(s.path.ljust(w) for s, w in zip(summaries, widths)))
    for k in labels:
        print(k.ljust(left) + "  " + "  ".join(r[k].ljust(w) for r, w in zip(table, widths)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
