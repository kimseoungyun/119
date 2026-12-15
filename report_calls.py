"""Render an aggregate report without exposing call IDs, transcripts or paths."""
import argparse
import json
from pathlib import Path


def num(value, delta=False):
    if value is None:
        return "—"
    return format(value, "+.4f" if delta else ".4f")


def render(r):
    synthetic = r["source"] == "SYNTHETIC ONLY"
    title = "합성 입력으로 확인한 실행 결과" if synthetic else "로컬 특징 비교 결과"
    lines = [f"# 119 | {title}", "",
             "**합성 검증 전용입니다. 실제 신고 성능을 나타내지 않습니다.**" if synthetic else
             "**입력 출처와 사건 매핑은 별도 확인이 필요합니다.**", "",
             f"평가 분할 {r['split']} · 그룹 {r['unit']} · 학습 {r['fits']}회 · "
             f"시드 {r['seeds']} · 각 {r['epochs']}에포크 · PyTorch {r['torch']}", "",
             f"분할 지문 `{r['fingerprint']}`", ""]
    if "input_digest" in r:
        lines += [f"입력 지문 `{r['input_digest']}`", ""]
    if r["unit"] == "record":
        lines += ["**녹취 단위 탐색입니다. 동일 사건의 다른 통화가 섞였을 수 있습니다.**", ""]
    lines += ["## 분할 점검", "", "감정 순서는 불안/걱정, 당황/난처, 중립, 기타부정입니다. 긴급도는 하, 중, 상 순서입니다.",
              "", "| 분할 | 그룹 | 통화 | 완전 쌍 | 결측 [글, 음성] | 완전 쌍 감정 | 완전 쌍 긴급도 |",
              "|---|---:|---:|---:|---|---|---|"]
    for key, v in r["audit"].items():
        lines.append(f"| {key} | {v['groups']} | {v['calls']} | {v['paired']} | {v['missing']} | "
                     f"{v['paired_classes']['emotion']} | {v['paired_classes']['urgency']} |")
    lines += ["", "## 같은 통화에서 비교한 성능", "",
              "괄호는 시드 간 표본 표준편차입니다. 최저값은 각 과제의 가장 낮은 시드 점수입니다.", "",
              "| 모델 | 감정 Macro F1 | 최저 | 긴급도 Macro F1 | 최저 | 상 재현율 |",
              "|---|---:|---:|---:|---:|---:|"]
    s = r["summary"]
    models = sorted({key.rsplit("/", 2)[0] for key in s})
    for model in models:
        row = [model]
        for task in ("emotion", "urgency"):
            v = s[f"{model}/{task}/paired"]
            row += [f"{num(v['mean'])} ({num(v['sd'])})", num(v["worst"])]
        lines.append("| " + " | ".join(row + [num(v["high_recall"])]) + " |")
    lines += ["", "## 비교별 변화", "",
              f"후보에서 기준을 뺀 값입니다. 구간은 같은 그룹을 {r['bootstrap']}회 쌍체 재표집한 결과입니다. "
              "하락 표시는 평균의 방향만 뜻합니다.", "",
              "| 기준 → 후보 | 과제 | Δ Macro F1 | 95% 구간 | Δ 상 재현율 | 하락한 지표 |",
              "|---|---|---:|---|---:|---|"]
    for d in r["deltas"]:
        lower = [label for key, label in (("macro", "F1"), ("high_recall", "상 재현율"))
                 if (d[key] or 0) < 0]
        lines.append(f"| {d['baseline']} → {d['candidate']} | {d['task']} | {num(d['macro'], True)} | "
                     f"[{num(d['ci95'][0])}, {num(d['ci95'][1])}] | {num(d['high_recall'], True)} | "
                     f"{', '.join(lower) or '—'} |")
    lines += ["", "## 입력 누락", "",
              "hide는 완전 쌍에서 해당 입력을 가린 경우입니다. missing은 처음부터 해당 입력이 없는 별도 표본입니다. "
              "소수 표본에서는 일부 클래스가 없어도 고정 클래스 수로 Macro F1을 계산합니다.", "",
              "| 모델 | 과제 | 조건 | 건수 | Macro F1 | 완전 쌍 대비 Δ | 상 재현율 |",
              "|---|---|---|---:|---:|---:|---:|"]
    for key, v in s.items():
        model, task, cond = key.rsplit("/", 2)
        if cond == "paired":
            continue
        diff = v["mean"] - s[f"{model}/{task}/paired"]["mean"] if cond.startswith("hide") else None
        lines.append(f"| {model} | {task} | {cond} | {v['n']} | {num(v['mean'])} | "
                     f"{num(diff, True)} | {num(v['high_recall'])} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    content = render(json.loads(args.report.read_text(encoding="utf8")))
    with args.out.open("x", encoding="utf8") as f:
        f.write(content)
