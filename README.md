# opt-engine

Thompson sampling으로 환자(사용자)를 intervention(arm)에 배정하는 실험 엔진입니다.
결과가 쌓일수록 효과가 좋은 arm에 더 많이 배정하면서, 다른 arm도 계속 시험합니다.

- 지표: `success`(V1, 성공률) 또는 `profit`(V2, 매출 − 운영 비용)
- arm 수: 제한 없음
- 실행: Python 3.9+, 표준 라이브러리만 사용 (Snowflake 배포 제외)

## 빠른 시작: 데모

```bash
python3 -m opt_engine.demo            # 영어, 간단한 버전 (http://127.0.0.1:8200)
python3 -m opt_engine.demo.revenue    # 영어, V2 수익 최적화 (http://127.0.0.1:8300)
python3 -m opt_engine.demo.compare    # 한국어, A/B test 비교 버전 (http://127.0.0.1:8100)
```

`demo`(V1)와 `demo.revenue`(V2)는 같은 영어 대시보드를 씁니다.
데모는 가상의 환자를 쓰며 환자 DB를 읽거나 쓰지 않습니다.

## 동작 방식

1. arm마다 성공/실패 수로 `Beta(1 + 성공, 1 + 실패)` 분포를 만듭니다.
2. 환자마다 모든 분포에서 값을 하나씩 뽑아, 가장 큰 arm에 배정합니다.
3. 배정에는 **전날까지의** 결과만 씁니다.
4. 환자는 실험당 한 번만 배정됩니다. 다시 요청하면 처음 배정을 돌려줍니다.

선택 설정:

| 설정 | 의미 | 기본값 |
| --- | --- | --- |
| `min_share` | 배정 묶음마다 arm별로 보장하는 최소 비율. 한 명씩 요청하면 확률적으로 보장 | 0 |
| `discount` | 결과가 하루 오래될 때마다 곱하는 가중치. 환경 변화를 따라가지만, 변화가 없으면 손해가 조금 있음 | 1 (할인 없음) |

## V2: 수익 최적화 (`profit`)

환자 한 명당 **성공 확률 × 성공 1건의 매출 − arm의 비용**이 가장 큰 arm을 고릅니다.

- 성공 확률은 V1과 같은 Beta 분포입니다.
- 성공 1건의 매출은 Gamma 분포이고, 관찰한 매출로 갱신합니다.
- 비용은 arm에 배정한 환자 1명마다 드는 값이며, 결과와 관계없이 듭니다.
- `expected_revenue`는 데이터가 없을 때 쓰는 성공 1건의 예상 매출입니다. 성공 2건만큼의 가중치를 가집니다.

```bash
python3 -m opt_engine.cli create outreach phone pamphlet dietitian \
  --metric profit --expected-revenue 150 --cost phone=15 --cost pamphlet=2 --cost dietitian=60
python3 -m opt_engine.cli allocate outreach P001 P002
python3 -m opt_engine.cli outcome outreach P001 success --revenue 210
python3 -m opt_engine.cli cost outreach dietitian 45     # 다음 배정부터 적용
```

`profit` 실험에서는 성공에 매출이 꼭 필요하고, 과거 합계(`record`)에는 `--revenue`로 매출 합계를 넣습니다.
실험의 지표는 만든 뒤에 바꿀 수 없습니다.

## CLI

```bash
python3 -m opt_engine.cli create adherence A B C --min-share 0.05 --discount 0.97
python3 -m opt_engine.cli record adherence A 8 2 --date 2026-01-01   # 과거 합계: 성공 8, 실패 2
python3 -m opt_engine.cli allocate adherence P001 P002              # 또는 --file patients.txt
python3 -m opt_engine.cli outcome adherence P001 success
python3 -m opt_engine.cli status adherence                          # posterior, 1등일 확률
python3 -m opt_engine.cli policy adherence --min-share 0.1
python3 -m opt_engine.cli add-arm adherence D
python3 -m opt_engine.cli remove-arm adherence B
```

- DB는 `--db`로 지정합니다. 기본값은 명령을 실행한 폴더의 `opt_engine.db`입니다.
- `allocate`는 `patient_id,arm,assigned_on` CSV를 출력합니다.
- 성공과 실패는 **같은 추적 기간이 지난 뒤** 기록하세요. 성공만 먼저 넣으면 성공률이 부풀려집니다.
- `record`는 환자 ID가 없는 과거 합계용입니다. 같은 환자를 `outcome`에도 넣으면 두 번 집계됩니다.
- `outcome`과 `record`는 다시 보내면 덮어씁니다.

## HTTP API

```bash
python3 -m opt_engine.api --port 8000
```

| Method | Path | Body |
| --- | --- | --- |
| GET | `/experiments` | |
| POST | `/experiments` | `{"name", "arms", "prior_alpha"?, "prior_beta"?, "min_share"?, "discount"?, "metric"?, "expected_revenue"?, "costs"?}` |
| GET | `/experiments/{name}` | |
| PUT | `/experiments/{name}/policy` | `{"min_share"?, "discount"?}` |
| POST | `/experiments/{name}/arms` | `{"name", "cost"?}` |
| PUT | `/experiments/{name}/arms/{arm}` | `{"cost"}` |
| DELETE | `/experiments/{name}/arms/{arm}` | |
| PUT | `/experiments/{name}/observations` | `{"arm", "successes", "failures", "date"?, "revenue"?}` |
| POST | `/experiments/{name}/allocations` | `{"patient_ids", "date"?}` |
| GET | `/experiments/{name}/allocations/{patient_id}` | |
| PUT | `/experiments/{name}/outcomes` | `{"patient_id", "success", "date"?, "revenue"?}` |

인증이 없어서 `127.0.0.1`에서만 열립니다.

## 배포 (Snowflake + Azure ML)

하루 한 번 도는 배치입니다. [deploy/README.md](deploy/README.md)를 보세요.
아직 실제 Snowflake와 Azure에서는 실행해 보지 않았습니다.

## 폴더 구조

```
opt_engine/
  bandit.py      샘플링과 배정 (모든 진입점이 공유)
  service.py     SQLite 엔진
  cli.py         명령줄
  api.py         HTTP API
  batch.py       Snowflake 일일 배치
  demo/          simple (영어), revenue (V2), compare (A/B 비교)
tests/           unit test
deploy/          Snowflake SQL, Azure ML 설정, 노트북
docs/v2-plan.md  V2 설계와 남은 항목
```

## 개발

```bash
python3 -m unittest                  # 테스트
pip install ruff
ruff check . && ruff format .        # 린트, 포맷 (설정: pyproject.toml)
```

환자 데이터에는 가명 ID를 쓰세요. SQLite 파일은 암호화되지 않습니다.
