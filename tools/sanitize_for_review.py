#!/usr/bin/env python3
"""
Deterministic terminology sanitizer for sending algorithm diffs/snippets
to an external math/control reviewer while preserving all math, signs,
matrix layouts, constants, and control flow.

Pure Python 3 standard library. Does NOT modify source files.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
from typing import List, Tuple

# Ordered longest/most-specific first to avoid partial clashes.
REPLACEMENTS: List[Tuple[str, str]] = [
  # Chinese terms
  ("抛体弹道", "带空气阻力的质点抛物轨迹"),
  ("弹道动力学", "质点轨迹动力学"),
  ("弹道解算", "抛物轨迹求解"),
  ("弹道", "抛物轨迹"),
  ("炮口", "发射原点"),
  ("枪管", "执行器轴线"),
  ("枪口", "发射原点"),
  ("弹丸", "球形质点"),
  ("装甲板", "平面标定板"),
  ("自瞄", "视觉伺服"),
  ("火控", "触发窗口控制"),
  ("开火", "触发输出"),
  ("实弹", "实测发射"),
  ("射击", "触发发射"),
  ("敌方", "目标方"),
  ("击打", "命中"),
  # English identifiers (case-insensitive word/snake-part aware)
  ("auto_aim", "visual_servo"),
  ("ballistic", "trajectory"),
  ("muzzle", "exit_origin"),
  ("bullet", "particle"),
  ("armor", "target_plate"),
  ("shoot", "trigger"),
  ("fire", "trigger"),
  ("gun", "actuator"),
]


def _match_case(src: str, dst: str) -> str:
  if src.isupper():
    return dst.upper()
  if src[0].isupper() and src[1:].islower():
    return dst[0].upper() + dst[1:]
  return dst


def sanitize_text(text: str) -> str:
  out = text
  for src, dst in REPLACEMENTS:
    if src.isascii():
      # Match ASCII tokens inside identifiers too (e.g. muzzle_z_offset -> exit_origin_z_offset)
      pattern = re.compile(re.escape(src), re.IGNORECASE)
      out = pattern.sub(lambda m, d=dst: _match_case(m.group(0), d), out)
    else:
      out = out.replace(src, dst)
  return out


def print_mapping() -> None:
  print("中性术语映射表（数值/符号/维度/控制流保持不变）：")
  for src, dst in REPLACEMENTS:
    print(f"  {src}  ->  {dst}")


def main() -> None:
  parser = argparse.ArgumentParser(
    description="将算法核心片段或 diff 脱敏为中性机器人学/数值计算术语（只读输出到 stdout）"
  )
  parser.add_argument("input", nargs="?", type=pathlib.Path, help="输入文件路径（省略则从 stdin 读取）")
  parser.add_argument("--show-map", action="store_true", help="打印术语映射表")
  parser.add_argument("--out", type=pathlib.Path, help="可选：写入输出文件")
  args = parser.parse_args()

  if args.show_map:
    print_mapping()
    return

  if args.input:
    raw = args.input.read_text(encoding="utf-8")
  else:
    raw = sys.stdin.read()

  sanitized = sanitize_text(raw)
  if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(sanitized, encoding="utf-8")
  else:
    sys.stdout.write(sanitized)


if __name__ == "__main__":
  main()
