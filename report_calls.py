"""Render an aggregate report without exposing call IDs, transcripts or paths."""
import argparse
import json
from statistics import mean
from pathlib import Path


def num(value, delta=False):
    if value is None:
        return "—"
    return format(value, "+.4f" if delta else ".4f")


def pair_screen(r):
    """Screen numbers only. A report cannot verify independence or data rights."""
    if r["source"] == "SYNTHETIC ONLY" or r["unit"] != "incident":
        return "보류 (합성 또는 녹취 단위)"
    features = r.get("features")
    if (not isinstance(features, dict) or features.get("layers") != [8, 24]
            or features.get("scope") not in ("caller", "dialogue") or not r.get("feature_digest")
            or not all(features.get("models", {}).get(k, {}).get("sha256") for k in ("text", "audio"))):
        return "보류 (추출 출처 부족)"
    if sorted(r["seeds"]) != [7, 17, 27] or r["epochs"] != 10 or r["bootstrap"] != 2000:
        return "보류 (실험 조건 불일치)"
    support = r["audit"][r["split"]].get("paired_groups")
    if not support or min(support["emotion"] + support["urgency"]) < 30 or support["urgency"][-1] < 100:
        return "보류 (사건 수 부족)"
    pair = ("concat/joint", "task_mix/joint")
    ds = {d["task"]: d for d in r["deltas"] if (d["baseline"], d["candidate"]) == pair}
    if set(ds) != {"emotion", "urgency"} or any(
            not d["ci95"] or d["invalid"] > .05 * r["bootstrap"] for d in ds.values()):
        return "보류 (비교 누락 또는 무효 재표집)"
    e, u = ds["emotion"], ds["urgency"]
    if not u["high_ci95"] or u["high_recall"] is None:
        return "보류 (상 재현율 정보 부족)"
    if min(e["macro"], u["high_recall"]) < -.01:
        return "중단 (보호 지표 평균 하락 한도 초과)"
    rates = [[v["high_to_low"] for v in r["runs"] if v["key"] == m + "/urgency/paired"] for m in pair]
    if any(len(row) != 3 or None in row for row in rates) or mean(rates[1]) > mean(rates[0]):
        return "보류 (상→하 비율 확인 필요)"
    if r["split"] == "valid":
        passed = u["macro"] >= .01 and sum(v > 0 for v in u["by_seed"]) >= 2
        return "파일럿 수치 충족, 독립 재검증 필요" if passed else "파일럿 진행 기준 미달"
    if r["split"] == "test" and r["fits"] == 0 and u["ci95"][0] > 0 and min(
            e["ci95"][0], u["high_ci95"][0]) >= -.01:
        return "평가 구간 기준 충족, 독립성·단일 과제·공유형 대조 확인 필요"
    return "보류 (독립 평가 요건 또는 구간 기준 미달)"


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
    layer_runs = [v for v in r["runs"] if v.get("mid_weight") is not None
                  and v["key"].endswith("/paired")]
    if layer_runs:
        lines += ["", f"**B1−B0 수치 점검 · {pair_screen(r)}**",
                  "", "실제 자료의 출처와 사건 매핑은 미검증 상태이며 자동 채택하지 않습니다.",
                  "", f"추출 설정 지문 `{r.get('feature_digest', '미기록')}`"]
        if synthetic:
            lines += ["", "합성 8층은 정답과 독립인 난수다. 이 비교로 실제 두 인코더 층의 유용성을 추정할 수 없다."]
        support = r["audit"][r["split"]].get("paired_groups")
        if support:
            lines += ["", f"평가 클래스별 독립 그룹 수는 감정 {support['emotion']}, 긴급도 {support['urgency']}입니다."]
            if min(support["emotion"] + support["urgency"]) < 30 or support["urgency"][-1] < 100:
                lines += ["", "**표본 수가 제안한 최소 점검선에 미달해 개선 판정을 보류합니다.**"]
        lines += ["", "## 음성층 가중치", "",
                  "B0은 concat/joint로 24층만 쓴다. B1은 task_mix/joint다. 24층 비중은 1에서 8층 비중을 뺀 값이다.",
                  "", "| 모델 | 과제 | 시드 | 8층 비중 | 상→하 비율 |", "|---|---|---:|---:|---:|"]
        for run in r["runs"]:
            model, task, cond = run["key"].rsplit("/", 2)
            if cond == "paired" and (run.get("mid_weight") is not None or model == "concat/joint"):
                lines.append(f"| {model} | {task} | {run['seed']} | {num(run.get('mid_weight') or 0.)} | "
                             f"{num(run.get('high_to_low'))} |")
    lines += ["", "## 비교별 변화", "",
              f"후보에서 기준을 뺀 값입니다. 구간은 같은 그룹을 {r['bootstrap']}회 쌍체 재표집한 결과입니다. "
              "하락 표시는 평균의 방향만 뜻합니다.", "",
              "필수 클래스가 빠진 재표집은 구간 계산에서 제외한다. 제외율이 5%를 넘으면 해석을 보류한다.",
              "", "| 기준 → 후보 | 과제 | Δ Macro F1 | 95% 구간 | Δ 상 재현율 | 상 95% 구간 | 제외 | 하락한 지표 |",
              "|---|---|---:|---|---:|---|---:|---|"]
    def interval(ci):
        return f"[{num(ci[0])}, {num(ci[1])}]" if ci else "—"
    for d in r["deltas"]:
        lower = [label for key, label in (("macro", "F1"), ("high_recall", "상 재현율"))
                 if (d[key] or 0) < 0]
        invalid = d.get("invalid")
        excluded = "—" if invalid is None else f"{invalid / r['bootstrap']:.1%}"
        lines.append(f"| {d['baseline']} → {d['candidate']} | {d['task']} | {num(d['macro'], True)} | "
                     f"{interval(d['ci95'])} | {num(d['high_recall'], True)} | "
                     f"{interval(d.get('high_ci95'))} | {excluded} | "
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
