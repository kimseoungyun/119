# 119 | B0·B1 서버 실행 가이드

## 비교 대상

| 식별자 | 119용 모델 | 학습 파라미터 |
|---|---|---:|
| B0 · concat/joint | KcELECTRA-base 12층과 XLS-R 300M 24층 연결 | 59,719 |
| B1 · task_mix/joint | 같은 텍스트와 감정·긴급도별 8층/24층 음성 가중합 연결 | 59,721 |

공식 인코더는 동결한다. 표의 개수에는 768→32 텍스트 투영, 1,024→32 음성 투영, 64→32 공유층, 4종·3종 분류 헤드가 포함된다. B1은 과제 t마다 음성 투영 전에 `sigmoid(theta_t) * z8 + (1 - sigmoid(theta_t)) * z24`를 계산한다. 두 스칼라는 0으로 초기화해 50:50으로 시작한다. z8과 z24는 훈련 완전 쌍으로 각각 표준화한다. 감정과 긴급도 CE를 평균한다. 기존 task_gate는 음성과 텍스트 사이의 게이트다.

B0은 팀 인코더 조합과 선행연구의 동결 특징 비교를 이용한 프로젝트 기준선이다. [TIMBRE](https://www.isca-archive.org/interspeech_2026/marchenko26_interspeech.pdf)는 1B 모델 층별 전이를, [Babar 외 프리프린트](https://arxiv.org/abs/2612.10494)는 동결층 혼합을 다뤘다. 이 논문들의 실험과 한국어 신고 2과제 실험은 데이터와 목표가 다르다. 300M의 8층은 사전에 지정한 후보이며 실제 성능은 미측정이다.

## 1. 서버 준비

저장소 루트, Linux Bash, Python 3.12 예시다. 승인된 서버에서 프로젝트와 동기화되지 않는 비공개 경로를 선택한다. 아래 명령은 데이터를 외부 API로 보내지 않는다. 환경과 모델을 받는 단계만 인터넷이 필요하다. 조직 정책에 따라 사전에 복사한 모델도 쓸 수 있다.

```bash
set -euo pipefail
umask 077
export BASE=/private/119
mkdir -p "$BASE"
python3.12 -m venv "$BASE/venv"
source "$BASE/venv/bin/activate"
nvidia-smi
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-encoders.txt
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.version.cuda)'
python -m unittest discover -s tests -v
python extract_layers.py --fetch --models "$BASE/models"
export HF_HUB_OFFLINE=1
```

[RTX 4090 사양](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/)은 24GB다. [PyTorch 2.8.0 설치 조합](https://pytorch.org/get-started/previous-versions/)에서 드라이버와 맞는 CUDA 빌드를 고른다. CPU 서버는 cu126을 cpu로 바꾸고 NVIDIA 확인 명령 두 개를 생략한 뒤 아래에서 --device cpu를 쓴다. 서버에서 --fetch는 한 번만 실행한다. 중단 후 같은 경로를 사용하면 revision.txt가 있는 인코더는 건너뛴다. 모델을 교체할 때는 새 디렉터리를 쓴다.

- [beomi/KcELECTRA-base](https://huggingface.co/beomi/KcELECTRA-base)와 [facebook/wav2vec2-xls-r-300m](https://huggingface.co/facebook/wav2vec2-xls-r-300m)의 스냅샷을 각각 models/text와 models/audio에 둔다. 수동 복사할 때 설정·토크나이저와 가중치를 함께 둔다. 모델 카드와 각 라이선스를 확인한다.
- GPU에서는 두 모델을 순차적으로 추론한다. FP32, 구간당 배치 1, 최대 10초, 패딩 없이 처리한다. 300M 파라미터 가중치만 약 1.2GB다. 단일 4090으로 충분할 것으로 예상하지만 실제 최고 사용량과 속도는 서버에서 확인해야 한다. 추출이 끝나면 PyTorch 최대 할당량을 MiB로 출력한다. 이 값은 다른 프로세스나 드라이버 전체 점유량과 다르다.
- 22,797통의 풀링된 특징은 FP32 기준 약 245 MiB다. WAV, TAR, 모델, 분할 정보는 별도다. B0과 B1의 학습은 CPU에서 한다. 현재 추출은 완료 후 한 파일에 저장하므로 장시간 작업 전 소규모 분할로 검사한다. 중간 추출 재시작 기능은 없다.

## 2. 입력을 한 가지 선택

같은 사건의 녹취는 항상 같은 분할에 둔다. 녹취 ID만 있으면 --groups를 생략하고 --record-only를 검사·실행·재평가에 붙인다. 이 경우 사건별 독립 검증을 주장할 수 없다. 공식 분할을 사용하는 경우 train, valid, test를 모두 지정한다. split 열을 생략하면 그룹 해시로 약 80/10/10이 되므로 공식 분할을 보존해야 할 때는 명시적으로 지정한다. 모든 통화에 감정과 긴급도 라벨이 필요하다. 훈련 완전 쌍에 각 클래스가 적어도 한 번 존재해야 한다.

### A. 압축을 해제한 AI Hub 원본

`$BASE/labels`에는 대상 JSON만, `$BASE/wav` 아래에는 WAV를 둔다. labels에서 읽는 recordId와 groups.csv의 recordId를 1:1로 맞춘다. 예시는 형식만 보여 준다.

```csv
recordId,incidentId,split
rec001,event001,train
rec002,event001,train
rec003,event002,valid
rec004,event003,test
```

JSON 최상위에 recordId, audioPath, sentiment, urgencyLevel과 utterances 또는 utterences를 둔다. speaker 1의 시작·종료 시각은 WAV 시작 기준 밀리초다. 동일 화자 구간의 중첩, 구간 역전, 파일 범위 초과, 잘못된 화자 코드와 중복 파일명을 거부한다. 원음에서 해당 구간을 이어 붙이고 같은 발화의 텍스트를 사용한다. 구간에 겹쳐 들어간 다른 화자의 음성은 분리하지 않는다. 전체 신고자 구간 기반 오프라인 평가다.

```bash
INPUT=(--labels "$BASE/labels" --wav-root "$BASE/wav" --groups "$BASE/groups.csv")
```

### B. 기존 CSV와 TAR

[CSV 스키마](EXPERIMENTS.md)를 따른다. CSV에 recordId, incidentId, text, audio_split_list 또는 audio_path, sentiment, urgencyLevel과 선택 열 split을 둔다. 한 통화의 WAV 여러 조각은 각 조각의 유효 프레임 수로 가중한다. 오디오와 전사 모두 신고자만 있으면 caller, 모두 대화 전체면 dialogue로 지정한다. 이 경로에서 화자 정렬은 입력 준비자의 확인이 필요하다.

```bash
INPUT=(--csv "$BASE/calls.csv" --tar "$BASE/audio.tar" --scope caller)
```

두 형식 모두 PCM16 8kHz 이상을 받아 모노 16kHz로 리샘플링한다. 짧은 마지막 조각을 버리지 않도록 한 음원을 10초 이하의 비슷한 길이로 나눈다. 25ms 미만의 개별 음성은 검사에서 중단한다. 텍스트는 특수 토큰 포함 128개 이내의 묶음으로 끝까지 읽고 본문 토큰만 평균한다. 전사나 음성 중 하나가 비면 마스크를 기록한다. 양쪽 모두 없는 통화는 오류다.

## 3. 검사 후 한 번에 비교

```bash
python extract_layers.py "${INPUT[@]}" --check-only
python run_layers.py "${INPUT[@]}" --models "$BASE/models" --device cuda \
  --suite pair --run-dir "$BASE/b0-b1"
```

검사 단계는 WAV를 전부 읽지만 가중치를 로드하지 않는다. 분할별 완전 쌍·라벨 수와 사건 대응을 확인한 뒤 두 번째 명령을 실행한다. run_layers.py는 네트워크를 끄고 검증 분할까지 실행한다. 결과 디렉터리는 새 이름을 사용한다.

| 출력 | 내용 |
|---|---|
| features.pt | 통화별 text, audio(24층), audio_mid(8층), 마스크, 레이블, 해시 처리된 키와 추출 정보 |
| heads/ | 모델별·시드별 분류기 가중치, 정규화 통계, 입력과 분할 지문 |
| valid.json | 시드별 점수, 혼동행렬, 기울기 진단, 상→하 비율, 8층 가중치, 사건 재표집 차이 |
| valid.md | 표본 수, 성능 하락, 95% 구간과 입력 결측 비교 |

기본값은 시드 7·17·27, 10에포크, 배치 64, AdamW 0.003, weight decay 0.01이다. 완전 쌍에 대해 학습하며, 기존 결측과 인위적 결측을 분리한다. 모든 과제에서 동일 사건 재표집을 2,000회 수행한다. 필수 클래스가 없는 반복은 해당 과제의 구간에서 제외한다. 제외율이 높으면 구간 해석을 보류한다.

## 4. 재추출 없이 대조군 실행

```bash
python run_layers.py --cache "$BASE/b0-b1/features.pt" --suite layers --run-dir "$BASE/ablation"
```

pair는 B0·B1 6회, layers는 단일 입력·단일 과제·Sum·Concat과 중간층 단독·50:50·학습형 공유 비율·과제별 비율을 합쳐 54회다. full은 비교용 게이트와 드롭을 더해 66회다. 처음부터 full을 지정하면 B0과 B1도 포함된다. --cache 경로는 기존 특징 파일을 읽고 새 디렉터리에는 헤드와 결과만 쓴다.

## 5. 최종 평가

모델과 비교 기준 확정 후에만 아래 명령을 실행한다. 검증에 사용한 동일 특징 파일과 동일 시드·에포크의 헤드를 불러온다. 입력·분할·통계가 맞지 않으면 중단한다. 출력 파일을 덮어쓰지 않는다.

```bash
python experiment.py --data "$BASE/b0-b1/features.pt" --suite pair --split test \
  --load-dir "$BASE/b0-b1/heads" --out "$BASE/b0-b1/test.json"
python report_calls.py "$BASE/b0-b1/test.json" "$BASE/b0-b1/test.md"
```

## 데이터 없이 확인

```sh
python run_layers.py --synthetic --suite pair --run-dir results/offline-demo
```

합성 8층은 독립 난수이며 B1에 불리할 수 있다. 이 명령은 정렬·학습·집계·저장 경로만 확인한다. 테스트의 소형 무작위 ELECTRA·Wav2Vec2와 실제 모델 가중치는 구분한다. 저장소에 실데이터와 특징 파일, 사전학습 가중치, 체크포인트를 커밋하지 않는다.
