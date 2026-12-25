![tests](https://github.com/sidd-24/order-extraction-small-llm/actions/workflows/tests.yml/badge.svg)

# A small language model that reads order e-mails

My [order agent](https://github.com/sidd-24/order-to-erp-agent) uses a large language model (120 billion parameters, in the cloud) to read customer orders. This project asks: **can a model that is about 200 times smaller do the same step on a laptop?**

I fine-tuned Qwen3 0.6B with LoRA for 29 minutes on a laptop graphics card and tested it on the same 93 documents as the large model.

![Bar chart: orders read completely right 5 % untrained, 90 % after training, 98 % large model; right decision 42 %, 91 % and 99 %; clean orders booked without a person 0 %, 83 % and 100 %](docs/comparison.png)

| 93 test documents | Small, untrained | **Small, trained** | Large (`gpt-oss-120b`) |
|---|---:|---:|---:|
| Orders read completely right | 4 of 88 | **79 of 88** | 86 of 88 |
| Right decision (book, ask a person, reject) | 39 of 93 | **85 of 93** | 92 of 93 |
| Clean orders booked without a person | 0 of 47 | **39 of 47** | 47 of 47 |
| Wrong orders booked | 4 | **0** | 0 |
| Seconds per document (median) | 6.0 | **9.3** | 10.1 |
| Runs on | laptop | **laptop** | cloud |

**The answer: almost.** Training makes the difference between useless and useful. The large model is still better. The small one sends 8 of 47 clean orders to a person who wouldn't be needed, but no customer data leaves the computer and there is no price per document.

## How it works

```mermaid
flowchart LR
    A[make_data.py<br/>2,000 made-up order e-mails<br/>with correct answers] --> B[train.py<br/>LoRA on Qwen3 0.6B]
    B --> C[predict.py<br/>reads the 93 test documents]
    C --> D[score.py<br/>matching, rules and scoring<br/>of order-to-erp-agent]
```

- **The task.** The model gets an e-mail or PDF order in German or English and answers with JSON: order number, delivery date, and article, quantity and unit of each line.
- **LoRA.** The model itself stays frozen. Only small extra matrices next to its layers are trained, 1.7 % of all values. That needs little memory, and the result is a 40 MB file.
- **Only the reading is replaced.** Matching articles, checking prices and stock, and deciding whether to book is still the code of the order agent, not the model.

## Is the test fair?

- **Nothing from the test is in the training.** The training e-mails order other products (office, kitchen, electrical, laboratory), from other customers, in other layouts. [Tests](tests/test_data.py) check this.
- **One attempt.** I judged the model on 100 made-up e-mails with unseen layouts and products first (233 of 238 order lines right) and ran the 93 documents once, at the end. I did not improve anything after seeing the result.
- **Same prompt and same scoring** for the small and the large model. The small one also gets the JSON format in the prompt, because it runs without the strict JSON mode of the cloud service.

## What goes wrong

Nine of the 88 orders contain a mistake. Most follow the same two patterns:

- **Commas in product names.** In "5 m Hydraulic hose 2SN DN12 (1/2 inch), 400 bar" the model read 400 bar as the quantity. Most test products have a comma in their name, but only a few of my training products do, so it probably learned that a comma ends the name.
- **Several writing styles in one e-mail.** The training e-mails use one style each, the test e-mails mix them.

Both could be fixed with better training data. I left it as it is, because a second score on the same documents would be too good.

**The zero wrong bookings include luck.** The rules of the order agent caught most mistakes, for example a unit that doesn't fit the article. But in one order (`case-063`) the model read 20 pieces instead of 1 carton, and it went to a person only because its order number was a duplicate. I would not let this model book orders on its own yet.

## Limitations

- All documents are synthetic, in training and test. Real customer mail is messier.
- 93 documents and one training run. Another run would give slightly different numbers.
- The results of the large model are the published ones of the order agent from November 2026. The agent has a few more safety rules since then, and there a second LLM step helps with unclear articles. Here such lines go to a person.
- The times are not a clean comparison: the small model ran on a laptop (RTX 4060), and the large one includes waiting for the free cloud service.
- The model can't work out dates. For "KW 38" (calendar week 38) it often names the wrong day. In the order agent, normal code does this.

## Run it

You need Python 3.11 and the order agent in the folder next to this one. Training and reading need an NVIDIA card with 8 GB. Scoring needs neither a graphics card nor an API key.

```bash
git clone https://github.com/sidd-24/order-to-erp-agent
git clone https://github.com/sidd-24/order-extraction-small-llm
cd order-extraction-small-llm
python -m venv .venv
.venv\Scripts\activate              # source .venv/bin/activate on Mac/Linux
pip install -r ../order-to-erp-agent/requirements.txt

python score.py                     # scores the saved answers in results/
python -m pytest -q                 # 18 tests

pip install -r requirements.txt     # from here on with a graphics card
python make_data.py                 # training e-mails
python train.py                     # about 30 minutes
python predict.py --documents validation
python predict.py                   # the 93 test documents, about 15 minutes
python plot.py
```

## Project structure

```
├── make_data.py      # made-up order e-mails with correct answers
├── train.py          # LoRA training
├── small_llm.py      # model, prompt, reading the answer
├── predict.py        # saves the model's raw answers
├── score.py          # sends the answers through the order agent and scores them
├── plot.py           # the chart above
├── agent_repo.py     # finds the order agent
├── results/          # raw answers, scores, training log
└── tests/
```

Built with Claude Code as a pair programmer. Model: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache 2.0).
