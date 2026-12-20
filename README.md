# Ballet vs Similar Motion — BlazePose 동작 분류

2026-2 AI & ML 기말 프로젝트 · 20242132 심나이

겉모습이 비슷한 발레 동작과 운동 동작 3쌍(6개 클래스)을 BlazePose 3D 키포인트와 MLP로 구분합니다.

| 발레 동작 | 비슷한 동작 |
|---|---|
| Plie | WideSquat |
| BalletJump (Sauté) | JumpingJack |
| Tendu | ShuffleDance |

## 1. 환경 설치

- Python 3.9 (실행에 쓴 환경: conda `ai_ml`, Python 3.9.25)

```bash
pip install -r requirements.txt
```

(conda를 쓴다면 `conda env create -f environment.yml`로 같은 환경을 만들 수 있습니다.)

## 2. 학습 명령

레포에는 이미 추출한 키포인트(`data/raw_keypoints`, `data/raw_keypoints_before`)와 데이터셋(`data/dataset`)이 들어 있어, 영상 없이 아래 순서로 다시 실행할 수 있습니다.

```bash
python scripts/p1_2_post_processing.py   # 높이 보정 (실험 1에서 사용, 결과는 data/processed)
python scripts/p2_create_dataset.py      # 30프레임 창(stride 15), 영상 단위 train/val 분할 → data/dataset
python scripts/p3_train_mlp.py           # MLP 학습 → checkpoints/best_mlp.pth, 혼동 행렬 → results/
python scripts/p4_predict.py             # 테스트 영상 예측 (아래 3번 참고)
```

- `scripts/p1_create_raw_keypoints.py`는 영상에서 키포인트를 뽑는 코드입니다. 영상은 레포에 없으므로, 처음부터 다시 뽑을 때만 영상을 `data/raw_videos`, `data/test_videos`에 넣고 실행합니다.
- 설정: Adam, lr 0.001, batch 16, 30 epochs, seed 42. 검증 정확도가 가장 높은 epoch의 모델을 저장합니다.

## 3. 데모 실행 방법

`scripts/p4_predict.py`의 `INPUT_PATH`를 테스트 키포인트 중 하나로 바꾼 뒤 실행합니다.

```python
INPUT_PATH = ROOT / "data" / "test_keypoints" / "Test_Plie.npz"
```

터미널에 동작별 예측 확률(30프레임 창들의 평균)이 출력되고, viser 3D 화면(브라우저)에서 동작이 반복 재생됩니다. 끝내려면 터미널에서 Ctrl+C를 누릅니다.

테스트 키포인트: `Test_Plie`, `Test_WideSquat`, `Test_BalletJump`, `Test_JumpingJack`, `Test_Tendu`, `Test_ShuffleDance` (학습 · 검증에 쓰지 않은 영상)

## 4. 결과 요약

| 실험 | 바꾼 것 | best val acc | 테스트 (6개) |
|---|---|---|---|
| 실험 0 베이스라인 MLP | - | 0.954 | 3 / 6 |
| 실험 1 높이 보정 | 키포인트 높이 보정 | 0.842 | - |
| 실험 2 Dropout 0.3 | Dropout 추가 | 0.851 | 2 / 6 |
| **실험 3 Plie 줄임 (최종)** | 가장 긴 Plie_05를 짧은 영상으로 교체 | 0.722 | **3 / 6** |

최종 모델(`checkpoints/best_mlp.pth`) 테스트 결과:

| 테스트 영상 | 예측 | |
|---|---|---|
| Plie | Plie 0.54 | ✓ |
| WideSquat | JumpingJack 0.57 | ✗ |
| BalletJump | BalletJump 0.43 | ✓ |
| JumpingJack | JumpingJack 0.65 | ✓ |
| Tendu | ShuffleDance 0.68 | ✗ |
| ShuffleDance | Plie 0.55 | ✗ |

검증 정확도는 높았지만 처음 보는 사람의 영상에서는 절반만 맞혔습니다. 동작마다 영상이 5개뿐인 데이터 양과 클래스 불균형이 주된 한계입니다. 자세한 분석은 기술 보고서에 있습니다.

## 과제 2 (3D 모션 데이터 후처리)

이 레포는 과제 2 코드에 이어 기말 프로젝트를 추가한 것입니다. 과제 2 파일은 그대로 두었습니다.

- `scripts/p1_2_post_processing.py`: 제공된 후처리(높이 보정)
- `scripts/p1_2_smoothing.py`: 높이 보정 + Savitzky-Golay 스무딩 (Bonus)

## 폴더 구성

```
scripts/                     p1 ~ p4 코드 (p1_2_smoothing.py는 과제 2)
utils/viser_test.py          3D 재생
data/raw_keypoints/          p1 출력 키포인트 (클래스 폴더의 *_target.npy는 실험 1용 높이 보정 데이터)
data/raw_keypoints_before/   학습에 쓴 키포인트 (클래스별 5개)
data/test_keypoints/         테스트 키포인트 6개
data/dataset/                X/y train · val, labels.json
checkpoints/best_mlp.pth     최종 모델 (실험 3)
results/                     실험별 혼동 행렬
```

원본 영상과 데모 영상은 레포에 올리지 않았습니다.
