# opt-engine

**Which option should the next person get?** This engine decides, and gets better at deciding as results come in.

[English](#english) · [한국어](#한국어)

---

## English

### The problem

You care for patients and you have three ways to help them:

- **A.** an extra phone call
- **B.** a reminder pamphlet
- **C.** counseling with a dietitian

You do not know which works best. The only way to find out is to try them on real people.

The usual way is an **A/B test**: split people equally for a few weeks, pick a winner, then use only the winner. It has two costs:

1. During the test, many people get the weaker options.
2. After the test, you stop learning. If things change (a new season, say), you do not notice.

This engine takes another way. It keeps trying all options, but **gives more people to the ones that have been working**. This kind of problem is called a *multi-armed bandit*, and each option is called an **arm**. The method used here is called *Thompson sampling*.

### How it works

**Step 1. Count results.** For each arm, count successes and failures. "Success" is whatever you decide, for example "the patient came to the follow-up visit".

**Step 2. Turn counts into a belief.** Say we have seen:

| Arm | Tried | Success | Failure | Observed rate |
| --- | --- | --- | --- | --- |
| A | 10 | 8 | 2 | 80% |
| B | 5 | 4 | 1 | 80% |
| C | 0 | 0 | 0 | unknown |

A and B both show 80%, but we are surer about A because it was tried more. The engine keeps this difference. It describes each arm with a curve (a *Beta distribution*) over "what the true success rate could be". Many results give a narrow curve. Few results give a wide one.

**Step 3. Draw and choose.** For each new patient, the engine picks one random number from each curve and gives the arm with the highest number. For one patient it might look like this:

| Arm | Number drawn | |
| --- | --- | --- |
| A | 0.71 | |
| B | **0.83** | this patient gets B |
| C | 0.40 | |

The next patient gets new draws, so the answer can differ. With the counts above, about 45 in 100 patients get A, 37 get B and 19 get C.

C still gets patients although nothing is known about it. Its curve is very wide, so it sometimes draws a high number. That is **exploration** (learning). Giving more patients to A and B is **exploitation** (using what you learned). The engine balances the two by itself.

**Step 4. Record what happened, and repeat.** Tomorrow's decisions use today's results. A weak arm gets fewer and fewer patients.

### V2: what if the options cost different amounts?

The most successful option is not always the best one. Suppose each success brings in $200:

| Arm | Success rate | Cost per patient | Profit per patient |
| --- | --- | --- | --- |
| Phone call | 40% | $15 | 0.40 × 200 − 15 = **$65** |
| Pamphlet | 30% | $2 | 0.30 × 200 − 2 = **$58** |
| Dietitian | 50% | $60 | 0.50 × 200 − 60 = **$40** |

The dietitian succeeds most often but earns the least. **V1** looks only at success, so it would prefer the dietitian. **V2** looks at profit, so it would prefer the phone call.

V2 works the same way, with one more unknown. For each patient and arm it draws a success rate *and* an amount per success, then compares `rate × amount − cost`. The engine is never told the real rates or amounts. It learns them.

### Try the demo (about 2 minutes)

You need Python 3.9 or newer. Nothing else to install.

```bash
git clone https://github.com/leesanghun9/opt-engine.git
cd opt-engine
python3 -m opt_engine.demo            # V1: success rate
python3 -m opt_engine.demo.revenue    # V2: profit
```

Your browser opens. Press `Ctrl+C` in the terminal to stop. All patients are **simulated**. Each demo has hidden true values that the engine cannot see.

**What to do, and what to look at:**

| Do this | Look at | What it shows |
| --- | --- | --- |
| Press **Play** | *Who got what, each day* | At first the arms are mixed. Then one color usually grows. |
| Keep watching | *What the engine believes* | Curves get narrower as evidence grows. |
| | *Total patients per intervention* | The favored arm's line climbs fastest. |
| Press **Reveal the hidden truth** | The three cards at the top | Did the engine find the best arm? |
| Press **Change the world** | The vertical line in the charts | The best arm changes. The engine slowly moves to the new one. |
| Change **Minimum share** | *Who got what* | Every arm keeps at least this share, so it can still prove itself. |
| Press **Start over** | Everything | A new run. In V1 the hidden rates are new too. |

**Only in V2:**

| Do this | What it shows |
| --- | --- |
| Compare the two **Total profit** numbers | V2 and V1 get the same simulated patients. Only the goal differs. |
| Lower the dietitian's **cost** from 60 to 10, then Play | V2 moves toward the dietitian. |
| Set all costs to 0, then **Start over** | Success and profit now point the same way, so V1 and V2 behave alike. |

**Things to keep in mind**

- The engine can be wrong, especially when arms are close. In 100 simulated runs of 60 days, V2 named the most profitable arm 87 times.
- The V2 demo is set up on purpose so that the most successful arm is not the most profitable. Otherwise V1 and V2 would look the same.

There is also a demo in Korean that compares the engine with a traditional A/B test: `python3 -m opt_engine.demo.compare`.

### Words used here

| Word | Meaning |
| --- | --- |
| arm | one option you can give, such as "phone call" |
| success / failure | whether it worked for that person |
| Beta distribution | the curve showing what a success rate could be |
| Thompson sampling | draw one number from each curve, choose the highest |
| minimum share (`min_share`) | the part of patients every arm is guaranteed, for example 5% |
| discount (`discount`) | how much older results fade each day, for example 0.97. 1 means never |

### Use it on your own data

```bash
# 1. Create an experiment with three arms
python3 -m opt_engine.cli create adherence phone pamphlet dietitian --min-share 0.05

# 2. Ask which arm each of today's patients should get (prints CSV)
python3 -m opt_engine.cli allocate adherence P001 P002 P003

# 3. Later, record what happened to each patient
python3 -m opt_engine.cli outcome adherence P001 success

# 4. See what the engine currently believes
python3 -m opt_engine.cli status adherence
```

For V2, give the costs and a first guess of the amount per success:

```bash
python3 -m opt_engine.cli create outreach phone pamphlet dietitian \
  --metric profit --expected-revenue 150 --cost phone=15 --cost pamphlet=2 --cost dietitian=60
python3 -m opt_engine.cli allocate outreach P001 P002
python3 -m opt_engine.cli outcome outreach P001 success --revenue 210
python3 -m opt_engine.cli cost outreach dietitian 45     # used from the next allocation
```

Rules worth knowing:

- A patient is assigned **once** per experiment. Asking again returns the same arm.
- Decisions use results up to **the day before**.
- Record successes and failures **after the same follow-up period**. If successes arrive first, rates look better than they are.
- Data is stored in `opt_engine.db` in the folder where you run the command, unless you pass `--db`.
- In V2, cost applies to every assigned patient, and revenue only to successes.
- Use made-up patient IDs, not names or medical record numbers. The database is not encrypted.

Other commands: `add-arm`, `remove-arm`, `policy` (change `min_share` or `discount`) and `record` (enter past totals without patient IDs). Add `--help` to any command.

### HTTP API

```bash
python3 -m opt_engine.api --port 8000
```

| Method | Path | Body (`?` = optional) |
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

The API has no login, so it only accepts connections from the same computer.

### Running it every day (Snowflake + Azure ML)

A daily job can read patients from Snowflake and write the assignments back. See [deploy/README.md](deploy/README.md) (Korean). **It has not yet been run against a real Snowflake or Azure account.**

### Project layout

```
opt_engine/
  bandit.py      the math: beliefs, draws, assignment
  service.py     experiments and results in SQLite
  cli.py         command line
  api.py         HTTP API
  batch.py       daily Snowflake job
  demo/          browser demos
tests/           automated tests
deploy/          Snowflake SQL, Azure ML settings, notebook
docs/v2-plan.md  V2 design and next steps (Korean)
```

### For developers

```bash
python3 -m unittest                  # tests
pip install ruff
ruff check . && ruff format .        # lint and format (settings: pyproject.toml)
```

---

## 한국어

**다음 사람에게 어떤 방법을 써야 할까?** 이 엔진이 정해 주고, 결과가 쌓일수록 더 잘 정합니다.

### 어떤 문제인가

환자를 돕는 방법이 세 가지 있습니다.

- **A.** 전화 한 번 더 하기
- **B.** 안내 팜플렛 보내기
- **C.** 영양사 상담

어느 것이 가장 좋은지는 모릅니다. 실제 사람에게 해 봐야 알 수 있습니다.

보통은 **A/B test**를 합니다. 몇 주 동안 똑같이 나눠 적용하고, 1등을 골라 그것만 씁니다. 여기에는 두 가지 비용이 있습니다.

1. test하는 동안 많은 사람이 덜 좋은 방법을 받습니다.
2. test가 끝나면 더 배우지 않습니다. 계절이 바뀌는 식으로 상황이 달라져도 알아채지 못합니다.

이 엔진은 다르게 합니다. 모든 방법을 계속 시도하되, **효과가 있었던 방법에 더 많은 사람을 배정**합니다. 이런 문제를 *multi-armed bandit*이라고 하고, 방법 하나하나를 **arm**이라고 부릅니다. 여기서 쓰는 방식은 *Thompson sampling*입니다.

### 어떻게 돌아가나

**1단계. 결과를 셉니다.** arm마다 성공과 실패를 셉니다. "성공"은 직접 정합니다. 예: "환자가 다음 진료에 왔다".

**2단계. 숫자를 믿음으로 바꿉니다.** 지금까지 이렇게 나왔다고 합시다.

| Arm | 시도 | 성공 | 실패 | 관찰된 성공률 |
| --- | --- | --- | --- | --- |
| A | 10 | 8 | 2 | 80% |
| B | 5 | 4 | 1 | 80% |
| C | 0 | 0 | 0 | 모름 |

A와 B는 둘 다 80%지만, A는 더 많이 해 봤으므로 더 확실합니다. 엔진은 이 차이를 버리지 않습니다. arm마다 "진짜 성공률이 얼마일 수 있는가"를 곡선(*Beta 분포*)으로 표현합니다. 결과가 많으면 곡선이 좁고, 적으면 넓습니다.

**3단계. 뽑아서 고릅니다.** 새 환자가 올 때마다 곡선에서 숫자를 하나씩 무작위로 뽑고, 가장 큰 arm을 배정합니다. 환자 한 명의 예입니다.

| Arm | 뽑힌 숫자 | |
| --- | --- | --- |
| A | 0.71 | |
| B | **0.83** | 이 환자는 B |
| C | 0.40 | |

다음 환자는 새로 뽑으므로 결과가 다를 수 있습니다. 위 숫자라면 100명 중 약 45명이 A, 37명이 B, 19명이 C를 받습니다.

C는 아무것도 모르는데도 환자를 받습니다. 곡선이 아주 넓어서 가끔 큰 숫자가 나오기 때문입니다. 이것이 **exploration**(탐색, 배우기)입니다. A와 B에 더 많이 배정하는 것은 **exploitation**(활용, 배운 것 쓰기)입니다. 엔진이 둘의 균형을 스스로 맞춥니다.

**4단계. 결과를 기록하고 반복합니다.** 내일의 결정에는 오늘의 결과가 반영됩니다. 약한 arm은 점점 적은 환자를 받습니다.

### V2: 방법마다 비용이 다르다면?

성공률 1등이 항상 가장 좋은 것은 아닙니다. 성공 1건이 $200를 벌어 준다고 합시다.

| Arm | 성공률 | 환자당 비용 | 환자당 수익 |
| --- | --- | --- | --- |
| 전화 | 40% | $15 | 0.40 × 200 − 15 = **$65** |
| 팜플렛 | 30% | $2 | 0.30 × 200 − 2 = **$58** |
| 영양사 | 50% | $60 | 0.50 × 200 − 60 = **$40** |

영양사 상담은 가장 자주 성공하지만 가장 적게 남습니다. **V1**은 성공만 보므로 영양사를 선호하고, **V2**는 수익을 보므로 전화를 선호합니다.

V2도 방식은 같고, 모르는 것이 하나 늘어날 뿐입니다. 환자마다, arm마다 성공률**과** 성공 1건의 금액을 뽑아서 `성공률 × 금액 − 비용`을 비교합니다. 진짜 성공률과 금액은 알려주지 않으며, 엔진이 배워 갑니다.

### 데모 해 보기 (약 2분)

Python 3.9 이상이면 됩니다. 따로 설치할 것은 없습니다.

```bash
git clone https://github.com/leesanghun9/opt-engine.git
cd opt-engine
python3 -m opt_engine.demo            # V1: 성공률
python3 -m opt_engine.demo.revenue    # V2: 수익
```

브라우저가 열립니다. 끝낼 때는 터미널에서 `Ctrl+C`를 누릅니다. 환자는 모두 **가상**입니다. 데모마다 엔진이 볼 수 없는 정답이 숨어 있습니다. 데모 화면은 영어입니다.

**해 볼 것과 볼 곳**

| 이렇게 하고 | 여기를 보면 | 알 수 있는 것 |
| --- | --- | --- |
| **Play** 누르기 | *Who got what, each day* | 처음에는 섞여 있다가, 보통 한 색이 늘어납니다. |
| 계속 지켜보기 | *What the engine believes* | 근거가 쌓일수록 곡선이 좁아집니다. |
| | *Total patients per intervention* | 선호되는 arm의 선이 가장 빨리 올라갑니다. |
| **Reveal the hidden truth** | 위의 카드 3개 | 엔진이 1등을 맞혔는지 |
| **Change the world** | 그래프의 세로선 | 1등이 바뀌고, 엔진이 천천히 새 1등으로 옮겨 갑니다. |
| **Minimum share** 바꾸기 | *Who got what* | 모든 arm이 최소 이만큼은 받아서, 다시 증명할 기회가 남습니다. |
| **Start over** | 전체 | 새로 시작합니다. V1에서는 정답도 새로 정해집니다. |

**V2에만 있는 것**

| 이렇게 하면 | 알 수 있는 것 |
| --- | --- |
| **Total profit** 두 숫자 비교 | V2와 V1은 같은 가상 환자를 받고, 목표만 다릅니다. |
| 영양사 **비용**을 60에서 10으로 낮추고 Play | V2가 영양사 쪽으로 옮겨 갑니다. |
| 모든 비용을 0으로 두고 **Start over** | 성공과 수익의 방향이 같아져 V1과 V2가 비슷하게 움직입니다. |

**알아둘 점**

- 엔진은 틀릴 수 있습니다. 특히 arm끼리 차이가 작을 때 그렇습니다. 60일 시뮬레이션을 100번 했을 때 V2가 가장 남는 arm을 맞힌 것은 87번입니다.
- V2 데모는 성공률 1등과 수익 1등이 다르도록 일부러 설정했습니다. 그렇지 않으면 V1과 V2가 똑같아 보입니다.

전통적인 A/B test와 비교하는 한국어 데모도 있습니다: `python3 -m opt_engine.demo.compare`.

### 용어

| 용어 | 뜻 |
| --- | --- |
| arm | 줄 수 있는 방법 하나. 예: "전화" |
| success / failure | 그 사람에게 효과가 있었는지 |
| Beta 분포 | 성공률이 얼마일 수 있는지 보여주는 곡선 |
| Thompson sampling | 곡선마다 숫자를 하나 뽑아 가장 큰 것을 고르기 |
| 최소 배정 비율 (`min_share`) | 모든 arm에 보장하는 환자 비율. 예: 5% |
| discount (`discount`) | 지난 결과가 하루마다 흐려지는 정도. 예: 0.97. 1이면 흐려지지 않음 |

### 내 데이터로 쓰기

명령은 위 영어 설명의 [Use it on your own data](#use-it-on-your-own-data)와 같습니다. 순서는 다음과 같습니다.

1. `create`: 실험과 arm 만들기
2. `allocate`: 오늘 환자마다 어떤 arm인지 받기 (CSV 출력)
3. `outcome`: 나중에 환자별 결과 기록
4. `status`: 엔진이 지금 무엇을 믿는지 보기

꼭 알아둘 규칙:

- 환자는 실험당 **한 번만** 배정됩니다. 다시 물으면 같은 arm이 나옵니다.
- 결정에는 **전날까지의** 결과를 씁니다.
- 성공과 실패는 **같은 추적 기간이 지난 뒤** 기록하세요. 성공만 먼저 들어오면 성공률이 실제보다 좋아 보입니다.
- 데이터는 `--db`를 지정하지 않으면 명령을 실행한 폴더의 `opt_engine.db`에 저장됩니다.
- V2에서 비용은 배정한 모든 환자에게 들고, 매출은 성공한 경우에만 생깁니다.
- 환자 ID는 이름이나 병록번호 대신 가명을 쓰세요. DB는 암호화되지 않습니다.

HTTP API, 폴더 구조, 개발 방법은 위 영어 설명을 보세요. 매일 자동 실행(Snowflake + Azure ML)은 [deploy/README.md](deploy/README.md)에 있으며, **실제 Snowflake와 Azure 계정에서는 아직 실행해 보지 않았습니다.**
