# 119 · RTX 4090 서버 실행 순서

**실험용 데이터와 모델 가중치는 서버에서 직접 받는다.** 원본 연구 범위에 맞춰 [AI Hub 71768](https://www.aihub.or.kr/aihubdata/data/view.do?aihubDataSe=data&dataSetSn=71768) 중 인천 구급·구조·기타·화재 훈련 및 검증 음성과 라벨 ZIP 16개를 선택했다.

## 0. GitHub에서 서버용 브랜치 받기

Linux Bash 기준이다. 서버 홈에서 아래를 실행한다. 같은 이름의 디렉터리가 있으면 새 작업 경로를 사용한다.

```bash
git clone --single-branch --branch server-4090 https://github.com/kimseoungyun/119.git 119-4090
cd 119-4090
git rev-parse HEAD
export BASE="$HOME/119-private"
export PYTHON=python3.12
```

재실행할 때는 사용한 커밋을 기록한다. 코드 갱신은 실행 중인 실험이 끝난 뒤 저장소에서 `git pull --ff-only`로 진행한다.

승인된 전용 스토리지가 따로 있으면 BASE를 해당 절대 경로로 바꾼다. 재접속 시 같은 BASE를 다시 지정한다. 스크립트는 BASE 아래에 모든 출력물을 쓴다. 현재 계정만 접근하도록 권한을 확인한다. 압축 원본 약 17.4GB와 병합·해제·모델·환경 용량을 고려해 150GB 이상 여유를 권장한다. 실제 사용량은 서버에서 확인한다.

## 1. 환경 준비

NVIDIA 드라이버가 설치된 Linux, Python 3.12와 venv, curl, tar, 기본 유틸리티를 사용한다. 먼저 nvidia-smi로 배정받은 GPU를 확인한다. 다중 GPU 서버라면 관리자가 지정한 CUDA_VISIBLE_DEVICES를 따른다.

```bash
bash server4090.sh setup
bash server4090.sh smoke
```

setup은 독립 가상환경을 만들고 PyTorch 2.8.0 cu126, 고정한 추출 의존성, CUDA 텐서 계산 및 로컬 테스트를 검사한다. CUDA 12.8 빌드가 필요하면 setup 앞에 CUDA_BUILD=cu128을 붙인다. smoke는 가상 통화로 결과 저장만 점검하는 선택 단계다. 다른 단계에서 가상환경을 따로 활성화할 필요가 없다.

## 2. 승인된 서버에서 AI Hub 내려받기

[AI Hub 이용정책](https://aihub.or.kr/intrcn/guid/usagepolicy.do)과 데이터별 사용 승인을 확인한다. [공식 셸 안내](https://www.aihub.or.kr/devsport/apishell/list.do)에 따라 본인 계정으로 71768 다운로드 승인과 API 키를 준비한다. 아래 명령은 지정된 서버에서만 실행한다.

```bash
bash download_incheon.sh --list
bash server4090.sh download
```

첫 줄은 파일 키만 출력한다. 두 번째 줄은 공식 aihubshell을 HTTPS로 받고 키를 화면에 표시하지 않고 입력받는다. 소스·환경 파일에 키를 적지 않는다. 공식 셸의 인자에 키가 들어가므로 다른 계정이 프로세스 인자를 읽을 수 있는 공유 환경에서는 이 명령을 피하고 관리자가 허용한 다운로드 경로를 사용한다. 키를 채팅에 보내지 않는다.

이미 데이터가 서버에 있으면 download를 생략하고 아래 ZIP을 `$BASE/downloads` 하위에 둔다. 이 폴더가 비어 있지 않으면 다운로드 스크립트는 중단한다. 실패 시 기존 조각과 서버 잔여 용량을 확인한다. 분할 다운로드는 공식 도구의 병합이 끝나야 한다.

| ZIP 접두어 | 구급 | 구조 | 기타 | 화재 |
|---|---:|---:|---:|---:|
| TS_인천 | 539623 | 539624 | 539625 | 539626 |
| TL_인천 | 539687 | 539688 | 539689 | 539690 |
| VS_인천 | 539699 | 539700 | 539701 | 539702 |
| VL_인천 | 539711 | 539712 | 539713 | 539714 |

## 3. 압축 해제와 분할

아래 두 경로 중 하나만 실행한다. 공식 Validation은 최종 test로 봉인한다. 공식 Training에서 그룹 해시 기준 약 10%를 valid로 사용한다.

- 사건 대응표가 있다면 `$BASE/events.csv`에 UTF-8 헤더 `recordId,incidentId`와 모든 녹취의 대응을 담고 `bash server4090.sh prepare`를 실행한다. 동일 사건이 공식 훈련·검증 양쪽에 걸치면 중단한다.
- 녹취 ID만 있다면 `bash server4090.sh prepare-record`를 실행한다. 해당 실행은 녹취 단위 탐색이며 동일 사건의 재신고가 섞일 가능성이 있다. 사건 ID를 임의로 만들지 않는다.

결과는 prepared/labels, prepared/wav, prepared/split.csv와 prepared/unit이다. ZIP 파일 누락, 음성·전사 불일치, 중복 키나 같은 파일명은 오류로 처리한다. 기존 prepared 디렉터리는 덮어쓰지 않는다.

```bash
bash server4090.sh check
```

이 검사는 WAV 전체를 읽으므로 시간이 걸린다. 훈련 클래스 수·완전 쌍·시간 단위와 화자 코드가 맞는지 확인한다. JSON 필드와 전처리 조건은 [상세 가이드](SERVER.md)에 있다. 실제 배포 ZIP의 구조가 다르면 검사 오류를 먼저 해결한다.

## 4. 인코더 준비와 특징 추출

```bash
bash server4090.sh models
bash server4090.sh extract
```

models는 공개 모델 두 개를 서버의 models 아래에 받는다. extract는 오프라인으로 신고자 구간을 선택해 4090 한 장에서 순차 추론한다. 10초 이하의 16kHz 음성에서 XLS-R 300M의 8·24층, 대응 전사에서 KcELECTRA 12층을 추출한다. 출력은 `$BASE/features.pt`다. 최종 파일 단위로만 재사용할 수 있으므로 tmux 또는 서버 작업 스케줄러를 권장한다.

## 5. 베이스라인과 개선 모델 학습

```bash
bash server4090.sh train
cat "$BASE/b0-b1/valid.md"
```

동결 특징을 재사용해 B0 Concat과 B1 과제별 8·24층 혼합의 감정·긴급도 헤드를 CPU에서 학습한다. 시드 7·17·27과 10에포크, 총 6회다. heads/에 분류기와 정규화 통계, valid.json과 valid.md에 검증 결과를 저장한다. 개선 여부는 과제별 Macro F1과 긴급도 상 재현율로 확인한다. 별도 대조군이 필요하면 `RUN_NAME=ablation SUITE=layers bash server4090.sh train`으로 캐시를 재활용한다.

## 6. 확정 후에만 최종 평가

```bash
bash server4090.sh test
```

기본 B0·B1 체크포인트를 불러와 재학습 없이 test.json과 test.md를 작성한다. 최종 평가 결과로 모델을 다시 선택하지 않는다. 서버 외부에 신고 내용·가중치·식별자를 공유하지 않는다.
