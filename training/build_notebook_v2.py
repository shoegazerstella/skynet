"""Generate decision_model_v2.ipynb, the Google Colab (free T4) training notebook.

The notebook is one self-contained file: data_prep.py, metrics.py and data_extra.py are embedded in it.
It continues from the LoRA of run 1, saved on Google Drive, with 1000 more examples from Screen2AX.

    python training/build_notebook_v2.py

The saved notebook is the one that run 2 used. Generating it again after a change to an embedded file also
changes the name of the run folder on Drive, so Colab then starts a new run instead of finding run 2.

The install cell and the model setup follow the Unsloth notebook "Qwen3_5_(2B)_Vision.ipynb"
(https://github.com/unslothai/notebooks, LGPL-3.0). Uses only the standard library.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSISTANT = HERE.parent / "assistant"           # data_prep.py and metrics.py are shared with the app
CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


def embed(name):
    """A cell that writes one of the project's files on Colab."""
    path = next(f / name for f in (HERE, ASSISTANT) if (f / name).exists())
    code(f"%%writefile {name}\n" + path.read_text())


md("""
# Decision model for macOS screenshots, run 2: more data (Colab, free T4)

Fine-tunes `unsloth/Qwen3.5-2B` with a 16-bit LoRA. **Input:** a macOS window screenshot with letter tags on some elements, plus a task. **Output:** exactly one letter (A-X), or `0` when no tagged element is right.

**How to run:** choose *Runtime > Change runtime type > T4 GPU*, then *Runtime > Run all*, and allow access to Google Drive when asked. After a disconnect, press *Run all* again: finished parts are reused and training resumes from the last complete checkpoint.

- **It never clicks.** The model only predicts a letter. Nothing here controls a mouse, a keyboard or an app.
- **Non-commercial use only.** The data is [macpaw-research/GUIrilla-Task](https://huggingface.co/datasets/macpaw-research/GUIrilla-Task), licensed CC-BY-NC-4.0. Treat the prepared data, the adapter and merged models the same way.
- **What changed from run 1:** 1000 more training examples, from [Screen2AX-Task](https://huggingface.co/datasets/macpaw-research/Screen2AX-Task) and [Screen2AX-Tree](https://huggingface.co/datasets/macpaw-research/Screen2AX-Tree) (Apache-2.0). Training continues from the LoRA of run 1, for one pass over the 500 old and 1000 new examples. The old ones are kept so the model does not forget them. Validation and test sets are the same.
- **Before you start:** run 1 must be finished, and its folder must be on the same Google Drive.
- **It is only an experiment**, with 1500 training examples and 100 test examples. Training takes about one and a half times as long as run 1. If Colab disconnects, press *Run all* again.

The install cell and model setup come from the [Unsloth](https://github.com/unslothai/unsloth) notebook [`Qwen3_5_(2B)_Vision.ipynb`](https://github.com/unslothai/notebooks), licensed [LGPL-3.0](https://github.com/unslothai/notebooks?tab=LGPL-3.0-1-ov-file#readme). This notebook is a modified version of it.
""")


# ---------------------------------------------------------------- 1. gpu check and installation

md("""
## 1. GPU check and installation
""")

code("""
import shutil, subprocess

gpu = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True) if shutil.which("nvidia-smi") else None
if gpu is None or gpu.returncode != 0:
    raise RuntimeError("No GPU found. Choose Runtime > Change runtime type > T4 GPU, then Runtime > Run all.")
print(gpu.stdout)
""")

code(r"""
%%capture
import os, importlib.util
!pip install --upgrade -qqq uv
if importlib.util.find_spec("torch") is None or "COLAB_" in "".join(os.environ.keys()):
    try: import numpy, PIL; _numpy = f"numpy=={numpy.__version__}"; _pil = f"pillow=={PIL.__version__}"
    except: _numpy = "numpy"; _pil = "pillow"
    !uv pip install -qqq \
        "torch==2.8.0" "triton>=3.3.0" {_numpy} {_pil} torchvision "torchaudio==2.8.0" bitsandbytes xformers==0.0.32.post2 \
        "unsloth_zoo[base] @ git+https://github.com/unslothai/unsloth-zoo" \
        "unsloth[base] @ git+https://github.com/unslothai/unsloth"
    !uv pip install -qqq --no-deps "torchcodec==0.7.0"
elif importlib.util.find_spec("unsloth") is None:
    !uv pip install -qqq unsloth
!uv pip install --upgrade --no-deps "tokenizers>=0.22.0,<=0.23.0" trl==0.22.2 unsloth unsloth_zoo
!uv pip install transformers==5.2.0
!unsloth install-kernels
!uv pip install --no-deps --upgrade "torchao>=0.16.0"
""")

code("""
from importlib.metadata import PackageNotFoundError, version

def installed(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None

for name in ("torch", "transformers", "trl", "peft", "unsloth", "unsloth_zoo", "bitsandbytes"):
    print(f"{name:14s} {installed(name)}")
for name, wanted in (("transformers", "5.2.0"), ("trl", "0.22.2")):
    if installed(name) != wanted:
        raise RuntimeError(f"{name} is {installed(name)}, expected {wanted}. The install cell failed: remove its "
                           "first line (%%capture), run it again and read the messages.")
if installed("unsloth") is None:
    raise RuntimeError("Unsloth is not installed. Remove %%capture from the install cell and run it again.")

from unsloth import FastVisionModel, is_bfloat16_supported   # import Unsloth before transformers and trl
import torch

if not torch.cuda.is_available():
    raise RuntimeError("PyTorch cannot see the GPU. Choose Runtime > Restart session, then Run all.")
print(torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
""")


# ---------------------------------------------------------------- 2. settings and storage

md("""
## 2. Settings and storage

All settings are in the next cell. Results are stored in a folder whose name depends on the settings and on the data code, so changing a setting starts a new run and never mixes results.
""")

code("""
CFG = {
    "model": "unsloth/Qwen3.5-2B",
    "seed": 3407,
    # data
    "max_side": 1280, "n_train": 500, "n_val": 100, "n_test": 100, "none_fraction": 0.12,
    "n_extra": 1000, "extra_per_screen": 10,           # Screen2AX, training only
    # LoRA and training
    "start_from": "run_425ed5d8",                    # folder of run 1 on Drive
    "lora_r": 16, "lora_alpha": 16, "learning_rate": 1e-4, "epochs": 1,
    "batch_size": 2, "grad_accum": 4,                 # after an out-of-memory error: 1 and 8
    "warmup_steps": 5, "weight_decay": 0.001,
    # overfit check
    "overfit_n": 20, "overfit_lr": 2e-4, "overfit_round_steps": 40, "overfit_rounds": 6, "overfit_accuracy": 0.95,
}
# These do not change the results.
DRIVE_FOLDER = "decision_model"      # inside My Drive
SAVE_STEPS = 20                      # one checkpoint every 20 optimizer steps
KEEP_CHECKPOINTS = 2
MERGE_16BIT = False                  # True also writes the merged model (several GB) to Drive
""")

code("""
import os
from pathlib import Path

ON_DRIVE = False
try:
    from google.colab import drive
    drive.mount("/content/drive")
    BASE = Path("/content/drive/MyDrive") / DRIVE_FOLDER
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / ".write_test").write_text("ok")
    ON_DRIVE = True
except Exception as e:
    BASE = Path.cwd() / f"{DRIVE_FOLDER}_local"
    BASE.mkdir(parents=True, exist_ok=True)
    print("!" * 90)
    print(f"WARNING: Google Drive is not available ({type(e).__name__}: {e}).")
    print(f"Everything is saved in {BASE} and WILL BE LOST when this session ends.")
    print("!" * 90)
free_gb = shutil.disk_usage(BASE).free / 2**30
print("Saving to", BASE, f"({free_gb:.1f} GB free)")
if free_gb < 3:
    print("WARNING: little free space. The dataset and checkpoints may not fit.")
""")

md("""
The next three cells write the project's shared code: `data_prep.py`, `metrics.py` and `data_extra.py`.
""")

embed("data_prep.py")

embed("metrics.py")

embed("data_extra.py")

code('''
import gc, hashlib, json, math, time, zipfile
import data_extra, data_prep, metrics
from IPython.display import Image as ShowImage, Markdown, display
from PIL import Image

def short_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:8]

def write_text(path, text):
    """Write to a temporary name first, so a disconnect never leaves half a file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)

DATA_CODE = Path("data_prep.py").read_text()
DATA_CFG = {k: CFG[k] for k in ("seed", "max_side", "n_train", "n_val", "n_test", "none_fraction")}
DATA_KEY = short_hash([DATA_CFG, DATA_CODE])
EXTRA_CODE = Path("data_extra.py").read_text()
EXTRA_KEY = short_hash([DATA_KEY, CFG["n_extra"], CFG["extra_per_screen"], EXTRA_CODE])
RUN_DIR = BASE / f"run_{short_hash([CFG, DATA_CODE, EXTRA_CODE])}"
CHECKPOINTS = RUN_DIR / "checkpoints"
CHECKPOINTS.mkdir(parents=True, exist_ok=True)
write_text(RUN_DIR / "config.json", json.dumps(CFG, indent=2))
print("Run folder:", RUN_DIR)
RUN_1 = BASE / CFG["start_from"]
if not (RUN_1 / "final_lora.pt").exists():
    raise RuntimeError(f"{RUN_1 / 'final_lora.pt'} not found. Finish run 1 first, and allow access to the "
                       "same Google Drive. If run 1 has another folder name, set it in start_from.")
''')


# ---------------------------------------------------------------- 3. data

md("""
## 3. Data

Streams rows from many shards, reading only the needed columns, and draws the letter tags. Train, validation and test use different apps. In about 12% of the examples the right element is left untagged, so the answer is `0`.

The finished dataset is stored on Drive as one zip file and reused. Training reads a copy on the Colab disk, because reading many small files from Drive is slow.
""")

code('''
DATA_DIR = Path.cwd() / f"data_{DATA_KEY}"
DATA_ZIP = BASE / f"data_{DATA_KEY}.zip"
SIZES = {"train": CFG["n_train"], "val": CFG["n_val"], "test": CFG["n_test"]}

def new_folder(path):
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    return path

def unpack():
    """Copy the zip from Drive and unpack it. DATA_DIR appears only when everything is there."""
    local = Path.cwd() / DATA_ZIP.name
    shutil.copyfile(DATA_ZIP, local)
    tmp = new_folder(DATA_DIR.with_name(DATA_DIR.name + "_tmp"))
    with zipfile.ZipFile(local) as z:
        z.extractall(tmp)                                # also checks the CRC of every file
    os.replace(tmp, DATA_DIR)
    local.unlink()

def build_dataset(attempts=3):
    for attempt in range(1, attempts + 1):
        tmp = new_folder(DATA_DIR.with_name(DATA_DIR.name + "_tmp"))
        try:
            data_prep.build(tmp, CFG["n_train"], CFG["n_val"], CFG["n_test"], none_fraction=CFG["none_fraction"],
                            max_side=CFG["max_side"], seed=CFG["seed"])
            break
        except OSError as e:                             # network trouble while streaming
            if attempt == attempts:
                raise
            print(f"Attempt {attempt} failed ({type(e).__name__}: {e}). Starting again.")
            time.sleep(15)
    partial = DATA_ZIP.with_name(DATA_ZIP.name + ".tmp")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as z:       # PNG files are already compressed
        for p in sorted(tmp.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(tmp))
    os.replace(partial, DATA_ZIP)
    os.replace(tmp, DATA_DIR)

if not DATA_DIR.exists() and DATA_ZIP.exists():
    try:
        unpack()
        print("Reusing the dataset from", DATA_ZIP)
    except (zipfile.BadZipFile, OSError) as e:
        print(f"The saved dataset is damaged ({e}). Building it again.")
if not DATA_DIR.exists():
    build_dataset()

train, val, test = (data_prep.load_split(DATA_DIR, s) for s in ("train", "val", "test"))
for name, records in (("train", train), ("val", val), ("test", test)):
    assert len(records) == SIZES[name], f"{name}: {len(records)} examples, expected {SIZES[name]}"
    zeros = sum(r["answer"] == data_prep.NONE for r in records)
    print(f"{name:5s} {len(records)} examples, {zeros} with answer 0, {len({r['app_name'] for r in records})} apps")
data_prep.check({"train": train, "val": val, "test": test})
''')

md("""
**Extra training data.** Screen2AX has short commands such as "zoom out" on macOS windows. Screens that look like a validation or test screen, or that seem to belong to one of their apps, are left out. App names are not always known, so this check is good but not perfect. The first run downloads about 1.3 GB to the Colab disk and takes a few minutes. The result is saved on Drive and reused.
""")

code("""
EXTRA_DIR = Path.cwd() / f"extra_{EXTRA_KEY}"
EXTRA_ZIP = BASE / f"extra_{EXTRA_KEY}.zip"

def build_extra():
    tmp = new_folder(EXTRA_DIR.with_name(EXTRA_DIR.name + "_tmp"))
    data_extra.build_extra(tmp, val + test, CFG["n_extra"], CFG["extra_per_screen"], CFG["none_fraction"],
                           CFG["max_side"], CFG["seed"])
    partial = EXTRA_ZIP.with_name(EXTRA_ZIP.name + ".tmp")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as z:
        for p in sorted(tmp.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(tmp))
    os.replace(partial, EXTRA_ZIP)
    os.replace(tmp, EXTRA_DIR)

if not EXTRA_DIR.exists() and EXTRA_ZIP.exists():
    try:
        tmp = new_folder(EXTRA_DIR.with_name(EXTRA_DIR.name + "_tmp"))
        with zipfile.ZipFile(EXTRA_ZIP) as z:
            z.extractall(tmp)
        os.replace(tmp, EXTRA_DIR)
        print("Reusing the extra data from", EXTRA_ZIP)
    except (zipfile.BadZipFile, OSError) as e:
        print(f"The saved extra data is damaged ({e}). Building it again.")
if not EXTRA_DIR.exists():
    build_extra()

extra = data_prep.load_split(EXTRA_DIR, "train")
assert len(extra) == CFG["n_extra"], f"{len(extra)} extra examples, expected {CFG['n_extra']}"
guirilla_train = train
train = guirilla_train + extra
data_prep.check({"train": train, "val": val, "test": test})
print(f"Training set: {len(guirilla_train)} GUIrilla + {len(extra)} Screen2AX = {len(train)} examples")
data_prep.contact_sheet([r for r in extra if r["answer"] != data_prep.NONE][:4]
                        + [r for r in extra if r["answer"] == data_prep.NONE][:2], "preview_extra.png")
display(ShowImage("preview_extra.png", width=1400))
""")

md("""
**Check these six examples by eye.** The tag with the expected letter should be on the element that does the task. In the last two the right element has no tag, so the answer is `0`.
""")

code("""
tagged = [r for r in train if r["answer"] != data_prep.NONE]
untagged = [r for r in train if r["answer"] == data_prep.NONE]
data_prep.contact_sheet(tagged[:4] + untagged[:2], "preview.png")
display(ShowImage("preview.png", width=1400))
""")


# ---------------------------------------------------------------- 4. model

md("""
## 4. Model

First the longest example is measured, so the sequence limit can never cut image tokens. The image comes before the text everywhere: in training, in evaluation, and in `mlx-vlm` on a Mac.
""")

code('''
from transformers import AutoProcessor

def conversation(record, with_answer=True):
    """Unsloth message format. The image is a path: the collator opens it only when it is needed."""
    messages = [{"role": "user", "content": [
        {"type": "image", "image": record["path"]},
        {"type": "text", "text": data_prep.prompt_for(record)}]}]
    if with_answer:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": record["answer"]}]})
    return messages

def token_count(processor, record):
    with Image.open(record["path"]) as image:
        width, height = image.size
    ip = processor.image_processor
    n_image = ip.get_number_of_image_patches(height, width, {}) // ip.merge_size ** 2
    text = processor.apply_chat_template(conversation(record), tokenize=False)
    # The text already holds one image token, which the processor replaces with n_image tokens.
    return len(processor.tokenizer(text, add_special_tokens=False)["input_ids"]) - 1 + n_image

processor = AutoProcessor.from_pretrained(CFG["model"])
lengths = {r["path"]: token_count(processor, r) for r in train + val + test}
longest = max(train + val + test, key=lambda r: lengths[r["path"]])
real = processor(images=[Image.open(longest["path"]).convert("RGB")], add_special_tokens=False,
                 text=[processor.apply_chat_template(conversation(longest), tokenize=False)], return_tensors="pt")
assert real["input_ids"].shape[1] == lengths[longest["path"]], "the length estimate does not match the real processor"
LONGEST = lengths[longest["path"]]
MAX_LENGTH = math.ceil((LONGEST + 64) / 64) * 64
print(f"Longest example: {LONGEST} tokens. max_length = {MAX_LENGTH}")
del processor, real
''')

code("""
model = collator = None                        # when cells are run again, free the old model first
gc.collect()
torch.cuda.empty_cache()
model, tokenizer = FastVisionModel.from_pretrained(
    CFG["model"],
    max_seq_length = MAX_LENGTH,
    load_in_4bit = False,                      # 16-bit LoRA, not QLoRA
    use_gradient_checkpointing = "unsloth",
)
assert model.max_seq_length >= LONGEST, "Unsloth reduced max_seq_length: image tokens would be cut"
TOKEN_IDS = data_prep.check_single_tokens(tokenizer.tokenizer)
print("Every letter and 0 is a single token.")
""")

md("""
**Precision on a T4.** A T4 has no bfloat16, and Unsloth lists Qwen3.5 as unsafe for ordinary float16 training (NaN gradients). So Unsloth keeps the frozen weights in float16 and the LoRA weights in float32, turns automatic mixed precision off, and uses its own gradient scaler. On a GPU with bfloat16, bfloat16 mixed precision is used instead.
""")

code(r"""
model = FastVisionModel.get_peft_model(
    model,
    finetune_vision_layers     = True,
    finetune_language_layers   = True,
    finetune_attention_modules = True,
    finetune_mlp_modules       = True,
    r = CFG["lora_r"],
    lora_alpha = CFG["lora_alpha"],
    lora_dropout = 0,
    bias = "none",
    random_state = CFG["seed"],
    use_rslora = False,
    loftq_config = None,
)

def lora_params():
    return {n: p for n, p in model.named_parameters() if p.requires_grad}

def copy_lora():
    return {n: p.detach().cpu().clone() for n, p in lora_params().items()}

@torch.no_grad()
def restore_lora(state):
    params = lora_params()
    assert params.keys() == state.keys(), "the saved LoRA weights do not match this model"
    for n, p in params.items():
        p.copy_(state[n].to(p.device, p.dtype))
    FastVisionModel.for_training(model)        # also drops any LoRA copies cached for inference

def adapter_is_zero():
    b = [p for n, p in lora_params().items() if ".lora_B." in n]
    assert b, "no lora_B weights found"
    return all(not p.any() for p in b)

assert all(".lora_" in n for n in lora_params()), "something other than the LoRA is trainable"
assert all(p.dtype == torch.float32 for p in lora_params().values()), "LoRA weights must be float32"
assert adapter_is_zero()
START_LORA = copy_lora()                       # untrained adapter, used to reset after the overfit check
RUN_1_LORA = torch.load(RUN_1 / "final_lora.pt", map_location="cpu", weights_only=True)
assert {n: w.shape for n, w in RUN_1_LORA.items()} == {n: w.shape for n, w in START_LORA.items()}, \
    "the LoRA of run 1 does not fit this model"
assert all(torch.isfinite(w).all() for w in RUN_1_LORA.values()), "the LoRA of run 1 is damaged"
dtypes = {}
for p in model.parameters():
    dtypes[str(p.dtype)] = dtypes.get(str(p.dtype), 0) + p.numel()
print("Parameters by dtype:", {k: f"{v / 1e6:.0f}M" for k, v in dtypes.items()})
print("bfloat16 supported:", is_bfloat16_supported())
""")


# ---------------------------------------------------------------- 5. training batches

md("""
## 5. Training batches

`resize="max"` keeps the images at full size (the default can shrink them). The loss covers only the answer. The next cell prints the tokens that are trained: they must be the letter and `<|im_end|>` only. Unsloth already masks the template's final newline after `<|im_end|>`.
""")

code(r'''
from unsloth.trainer import UnslothVisionDataCollator

collator = UnslothVisionDataCollator(
    model, tokenizer,
    max_seq_length = MAX_LENGTH,
    resize = "max",
    train_on_responses_only = True,
    instruction_part = "<|im_start|>user\n",
    response_part = "<|im_start|>assistant\n<think>\n\n</think>\n\n",
)
IMAGE_TOKEN = tokenizer.tokenizer.convert_tokens_to_ids("<|image_pad|>")
END_OF_TURN = tokenizer.tokenizer.convert_tokens_to_ids("<|im_end|>")

def check_images(batch, records):
    """Every image token is present and no image was shrunk (one token covers 32 x 32 pixels)."""
    expected = (batch["image_grid_thw"].prod(-1) // 4).tolist()
    found = (batch["input_ids"] == IMAGE_TOKEN).sum(-1).tolist()
    assert found == expected, f"image tokens were cut: {found}, expected {expected}"
    for n, r in zip(expected, records):
        with Image.open(r["path"]) as image:
            full = round(image.width / 32) * round(image.height / 32)
        assert n >= 0.95 * full, f"{r['file_name']} was shrunk: {n} image tokens, expected {full}"

def check_batch(records):
    batch = collator([{"messages": conversation(r)} for r in records])
    check_images(batch, records)
    for labels, r in zip(batch["labels"], records):
        trained = labels[labels != -100].tolist()
        print(f"answer {r['answer']!r}: trained tokens {tokenizer.tokenizer.convert_ids_to_tokens(trained)}")
        assert trained == [TOKEN_IDS[r["answer"]], END_OF_TURN], "the loss must cover only the letter and <|im_end|>"

check_batch([tagged[0], untagged[0]])
check_batch([longest, tagged[1]])
''')


# ---------------------------------------------------------------- 6. test before training

md("""
## 6. Test before training

The model reads the image and the prompt once. Only the logits of the letters shown in that image, plus `0`, are compared. The result is saved on Drive and reused after a disconnect, so it always describes the untrained model.
""")

code('''
AMP_DTYPE = torch.bfloat16 if is_bfloat16_supported() else torch.float16     # what Unsloth uses for inference

@torch.no_grad()
def last_logits(record):
    text = tokenizer.apply_chat_template(conversation(record, with_answer=False), add_generation_prompt=True,
                                         enable_thinking=False, tokenize=False)
    image = Image.open(record["path"]).convert("RGB")
    inputs = tokenizer(images=[image], text=[text], add_special_tokens=False, return_tensors="pt")
    check_images(inputs, [record])
    assert inputs["input_ids"].shape[1] <= MAX_LENGTH
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        out = model(**inputs.to("cuda"), logits_to_keep=1, use_cache=False)  # logits of the last position only
    logits = out.logits[0, -1].float().cpu()
    assert torch.isfinite(logits).all(), f"NaN or infinite logits for {record['file_name']}"
    return logits

def predict(records, name):
    FastVisionModel.for_inference(model)
    start, preds = time.time(), []
    for i, r in enumerate(records, 1):
        preds.append(metrics.predict_from_logits(last_logits(r), r, TOKEN_IDS))
        if i % 25 == 0 or i == len(records):
            print(f"{name}: {i}/{len(records)} examples, {time.time() - start:.0f} s")
    return preds

def saved_predictions(path, records):
    """Load saved predictions, only if they belong to exactly these examples."""
    if not path.exists():
        return None
    preds = metrics.load_predictions(path)
    same = [(p["file_name"], p["answer"]) for p in preds] == [(r["file_name"], r["answer"]) for r in records]
    return preds if same else None

def save_predictions(preds, path):
    tmp = path.with_name(path.name + ".tmp")
    metrics.save_predictions(preds, tmp)
    os.replace(tmp, path)

before = saved_predictions(RUN_DIR / "test_before.jsonl", test)
if before is None:
    assert adapter_is_zero(), "The adapter is already trained. Restart the session and run all cells again."
    before = predict(test, "test, before training")
    save_predictions(before, RUN_DIR / "test_before.jsonl")
else:
    print("Reusing the saved predictions of the untrained model.")
display(Markdown(metrics.report(before)))
''')


# ---------------------------------------------------------------- 7. training code

md("""
## 7. Training code

If the GPU runs out of memory with batch 2 x 4, training continues with batch 1 x 8. Both use 8 examples per optimizer step, so checkpoints stay compatible. The choice is saved with the run. A checkpoint counts as complete only when its last file, `COMPLETE.json`, lists every other file with the right size.
""")

code('''
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer

BATCH_FILE = RUN_DIR / "batch.json"
FINAL_LORA = RUN_DIR / "final_lora.pt"
OVERFIT_OK = RUN_DIR / "overfit_passed.json"

def batch_setting():
    if BATCH_FILE.exists():
        return tuple(json.loads(BATCH_FILE.read_text()))
    return CFG["batch_size"], CFG["grad_accum"]

def free_memory():
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()

class MarkComplete(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        sizes = {str(p.relative_to(folder)): p.stat().st_size for p in folder.rglob("*")
                 if p.is_file() and p.name != "COMPLETE.json"}
        write_text(folder / "COMPLETE.json", json.dumps(sizes))

def last_checkpoint():
    """Newest complete checkpoint, or None."""
    folders = [p for p in CHECKPOINTS.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()]
    for folder in sorted(folders, key=lambda p: -int(p.name.split("-")[-1])):
        try:
            sizes = json.loads((folder / "COMPLETE.json").read_text())
            needed = {"adapter_model.safetensors", "trainer_state.json", "optimizer.pt", "scheduler.pt"}
            if needed <= sizes.keys() and all((folder / f).stat().st_size == n for f, n in sizes.items()):
                return folder
        except (OSError, ValueError):
            pass
        print("Ignoring the incomplete checkpoint", folder.name)
    return None

def make_trainer(records, output_dir, batch, accum, learning_rate, **extra):
    return SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        data_collator = collator,
        train_dataset = [{"messages": conversation(r)} for r in records],
        callbacks = [MarkComplete()],
        args = SFTConfig(
            output_dir = str(output_dir),
            per_device_train_batch_size = batch,
            gradient_accumulation_steps = accum,
            learning_rate = learning_rate,
            warmup_steps = CFG["warmup_steps"],
            weight_decay = CFG["weight_decay"],
            optim = "adamw_8bit",
            lr_scheduler_type = "linear",
            fp16 = not is_bfloat16_supported(),      # on a T4 Unsloth turns this off for Qwen3.5, see section 4
            bf16 = is_bfloat16_supported(),
            logging_steps = 5,
            seed = CFG["seed"],
            report_to = "none",
            packing = False,
            padding_free = False,
            # Required for vision fine-tuning with Unsloth:
            remove_unused_columns = False,
            dataset_text_field = "",
            dataset_kwargs = {"skip_prepare_dataset": True},
            max_length = MAX_LENGTH,
            **extra,
        ),
    )

def train_once(records, output_dir, batch, accum, learning_rate, resume=None, **extra):
    """Returns the training metrics, or None after an out-of-memory error."""
    trainer = None
    try:
        trainer = make_trainer(records, output_dir, batch, accum, learning_rate, **extra)
        assert trainer.args.max_length is None or trainer.args.max_length >= LONGEST, "max_length was reduced"
        print(f"batch {batch} x {accum}, fp16={trainer.args.fp16}, bf16={trainer.args.bf16}")
        result = trainer.train(resume_from_checkpoint=str(resume) if resume else None).metrics
    except RuntimeError as e:                        # torch's OutOfMemoryError is a RuntimeError
        if "out of memory" not in str(e).lower():
            raise
        result = None
    if trainer is not None:                          # drop the optimizer, so its GPU memory can be freed
        trainer.optimizer = trainer.lr_scheduler = None
        trainer.accelerator.free_memory()
    return result

def train_safely(records, output_dir, learning_rate, get_start, accum_divisor=1, **extra):
    """Train, and after an out-of-memory error try once more with batch 1.
    `get_start` prepares the LoRA weights and returns the checkpoint to resume from, or None."""
    while True:
        batch, accum = batch_setting()
        result = train_once(records, output_dir, batch, max(1, accum // accum_divisor), learning_rate,
                            resume=get_start(), **extra)
        free_memory()
        if result is not None:
            assert math.isfinite(result["train_loss"]), "The loss is NaN or infinite."
            return result
        if batch == 1:
            raise RuntimeError("Out of GPU memory even with batch 1. Set max_side to 1024 (then 768) in the "
                               "settings, choose Runtime > Restart session, and run all cells again.")
        write_text(BATCH_FILE, json.dumps([1, batch * accum]))
        print(f"Out of GPU memory with batch {batch}. Trying again with batch 1, accumulation {batch * accum}.")
''')


# ---------------------------------------------------------------- 8. overfit check

md("""
## 8. Overfit check

A setup that cannot learn 20 examples by heart will not learn 1500. This trains on 20 examples until at least 95% are right, within a fixed number of steps, and stops with an error otherwise. Then the LoRA goes back to its untrained state. The check is skipped when it already passed or when a checkpoint exists.
""")

code("""
def overfit_check():
    n_zero = max(2, round(CFG["overfit_n"] * CFG["none_fraction"]))
    small = tagged[:CFG["overfit_n"] - n_zero] + untagged[:n_zero]
    assert len(small) == CFG["overfit_n"]
    FastVisionModel.for_inference(model)
    reference = last_logits(small[0])

    seconds, passes, reached = 0.0, 0, 0.0
    for i in range(1, CFG["overfit_rounds"] + 1):
        weights = copy_lora()                            # start of this round, in case it runs out of memory
        m = train_safely(small, "overfit", CFG["overfit_lr"], get_start=lambda: restore_lora(weights),
                         accum_divisor=CFG["grad_accum"], max_steps=CFG["overfit_round_steps"], save_strategy="no")
        seconds += m["train_runtime"]
        passes += CFG["overfit_round_steps"] * CFG["batch_size"]
        reached = metrics.summarize(predict(small, "overfit check"))["all"]["accuracy"]
        print(f"Round {i}: accuracy {reached:.0%} on {len(small)} training examples, loss {m['train_loss']:.4f}")
        if reached >= CFG["overfit_accuracy"]:
            break

    # Always go back to the untrained adapter, and prove it.
    restore_lora(START_LORA)
    assert adapter_is_zero(), "the LoRA reset failed"
    assert all(torch.equal(p.detach().cpu(), START_LORA[n]) for n, p in lora_params().items()), "the LoRA reset failed"
    FastVisionModel.for_inference(model)
    # 16-bit logits are coarse, so a small difference is normal.
    assert torch.allclose(last_logits(small[0]), reference, atol=0.5), "the logits differ after the LoRA reset"

    if reached < CFG["overfit_accuracy"]:
        raise RuntimeError(
            f"Overfit check failed: {reached:.0%} on {len(small)} training examples after "
            f"{CFG['overfit_rounds'] * CFG['overfit_round_steps']} steps. Do not train on more data yet. Check: "
            "(1) the six examples above, are the letters readable and right? (2) the trained tokens in section 5, "
            "only the letter and <|im_end|>? (3) the loss in this cell, does it fall? NaN means a precision "
            "problem. (4) the Unsloth version printed in section 1, which is not pinned.")
    write_text(OVERFIT_OK, json.dumps({"accuracy": reached}))
    total = CFG["epochs"] * len(train)
    print(f"Passed. LoRA reset. Measured here: {seconds / passes:.1f} s per example, so the main training "
          f"({total} example passes) should take roughly {seconds / passes * total / 60:.0f} minutes.")

if FINAL_LORA.exists() or OVERFIT_OK.exists() or last_checkpoint():
    print("Skipped: this run already passed the overfit check.")
else:
    overfit_check()
""")


# ---------------------------------------------------------------- 9. training

md("""
## 9. Training

One pass over all examples, starting from the LoRA of run 1. A checkpoint is written to Drive every few steps and old ones are removed; Google Drive may keep removed files in its Bin. Validation accuracy is measured once at the end, only to report it. The test set is never used to choose anything.
""")

code("""
def start_or_resume():
    checkpoint = last_checkpoint()
    if checkpoint is None:
        restore_lora(RUN_1_LORA)
        assert not adapter_is_zero()
        print("Continuing from the LoRA of", CFG["start_from"])
    else:
        print("Resuming from", checkpoint.name)
    return checkpoint

if FINAL_LORA.exists():
    restore_lora(torch.load(FINAL_LORA, map_location="cpu", weights_only=True))
    print("Training already finished. Loaded the final adapter.")
else:
    torch.cuda.reset_peak_memory_stats()
    result = train_safely(train, CHECKPOINTS, CFG["learning_rate"], get_start=start_or_resume,
                          num_train_epochs=CFG["epochs"], save_strategy="steps", save_steps=SAVE_STEPS,
                          save_total_limit=KEEP_CHECKPOINTS)
    print(f"This session: {result['train_runtime'] / 60:.1f} minutes, "
          f"peak GPU memory {torch.cuda.max_memory_reserved() / 2**30:.1f} GB")
    final = copy_lora()
    assert all(torch.isfinite(w).all() for w in final.values()), "the trained LoRA has NaN or infinite values"
    tmp = FINAL_LORA.with_name("final_lora.tmp")
    torch.save(final, tmp)
    os.replace(tmp, FINAL_LORA)
assert not adapter_is_zero(), "the adapter is still untrained"
""")

code("""
model.save_pretrained(str(RUN_DIR / "lora"))             # LoRA only, in the standard PEFT format
tokenizer.save_pretrained(str(RUN_DIR / "lora"))
print("Adapter saved in", RUN_DIR / "lora")

val_after = saved_predictions(RUN_DIR / "val_after.jsonl", val)
if val_after is None:
    val_after = predict(val, "validation, after training")
    save_predictions(val_after, RUN_DIR / "val_after.jsonl")
s = metrics.summarize(val_after)
print(f"Validation accuracy: {s['all']['accuracy']:.1%} (random choice: {s['random_baseline']:.1%})")
""")


# ---------------------------------------------------------------- 10. test after training

md("""
## 10. Test after training

The same 100 test examples, scored in the same way. With 100 examples the intervals are wide, and there are only about 12 `0` cases, so read that row with care. *Coverage* is the share of examples at or above a confidence threshold; *precision* is the accuracy on those.
""")

code("""
after = saved_predictions(RUN_DIR / "test_after.jsonl", test)
if after is None:
    after = predict(test, "test, after training")
    save_predictions(after, RUN_DIR / "test_after.jsonl")
report = metrics.report(before, after)
write_text(RUN_DIR / "report.md", report)
display(Markdown(report))
""")

md("""
**Compared with run 1.** Same test examples, so the two models can be compared directly. *Before* in the table above is the untrained model.
""")

code(r"""
first = saved_predictions(RUN_1 / "test_after.jsonl", test)
if first is None:
    print("Run 1 has no test results for this test set.")
else:
    change = metrics.paired_change(first, after)
    low, high = change["ci95"]
    text = (f"Run 1: {metrics.summarize(first)['all']['accuracy']:.1%}. "
            f"Run 2: {metrics.summarize(after)['all']['accuracy']:.1%}. "
            f"Difference: {100 * change['change']:+.1f} points, 95% interval [{100 * low:+.1f}, {100 * high:+.1f}]. "
            + ("The interval includes zero, so this is not a clear difference." if low <= 0 <= high
               else "The interval does not include zero."))
    print(text)
    write_text(RUN_DIR / "compared_with_run_1.md", text + "\n")
""")

md("""
**Ten errors**, the most confident first. The green box marks the right element.
""")

code("""
if metrics.error_sheet(test, after, "errors.png", n=10) is None:
    print("No errors on the test set.")
else:
    shutil.copyfile("errors.png", RUN_DIR / "errors.png")
    display(ShowImage("errors.png", width=1400))
""")


# ---------------------------------------------------------------- 11. merge the lora and use it on a mac

md("""
## 11. Merge the LoRA and use it on a Mac

The adapter is in the `lora` folder of the run on Drive. To also get a merged 16-bit model, set `MERGE_16BIT = True` in section 2 and choose *Run all* again: finished parts are reused. The merged model takes several GB of Drive space.
""")

code("""
if MERGE_16BIT:
    # safe_serialization=None always writes safetensors, which mlx-vlm needs. The default may not on Colab's small CPU.
    model.save_pretrained_merged("decision_model_merged", tokenizer, save_method="merged_16bit",
                                 safe_serialization=None)
    assert list(Path("decision_model_merged").glob("*.safetensors")), "no safetensors files were written"
    if ON_DRIVE:
        shutil.copytree("decision_model_merged", RUN_DIR / "decision_model_merged", dirs_exist_ok=True)
        drive.flush_and_unmount()                        # wait until the upload is finished
    print("Merged model saved.")
else:
    print("Skipped. Set MERGE_16BIT = True to write the merged model.")
""")

md(r"""
Download the folder `decision_model_merged` from Drive to the Mac (Apple M5, 24 GB), into the project folder that holds `data_prep.py`. Then, in Terminal:

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate      # skip if the project already has .venv
uv pip install "mlx-vlm==0.7.6" numpy pillow

# Convert to MLX, 16-bit
python -m mlx_vlm.convert --hf-path ./decision_model_merged --mlx-path ./decision_model_mlx

# Optional: a smaller 8-bit version. Measure its accuracy again before trusting it.
python -m mlx_vlm.convert --hf-path ./decision_model_merged --mlx-path ./decision_model_mlx_8bit -q --q-bits 8

# Ask for one letter. The screenshot must already have letter tags, drawn as in data_prep.py.
PROMPT=$(python -c "import data_prep; print(data_prep.PROMPT.format(task='Open the settings'))")
python -m mlx_vlm.generate --model ./decision_model_mlx --image tagged.png \
  --prompt "$PROMPT" --max-tokens 1 --temperature 0
```

Thinking is off by default in `mlx_vlm.generate`, as in training. This command prints only the letter. For a confidence value, compare the logits of the letters in the image plus `0`, as `metrics.predict_from_logits` does.

The output is a suggestion for a person to read. Do not connect it to anything that clicks.

---
Based on a notebook by [Unsloth](https://github.com/unslothai/notebooks), licensed LGPL-3.0. Data: GUIrilla-Task by MacPaw Research, CC-BY-NC-4.0, non-commercial use only; Screen2AX-Task and Screen2AX-Tree by MacPaw Research, Apache-2.0.
""")


def build():
    cells = []
    for i, (kind, source) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"cell-{i:02d}", "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }


if __name__ == "__main__":
    out = HERE / "decision_model_v2.ipynb"
    out.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n")
    print(f"Wrote {out} ({len(CELLS)} cells)")
