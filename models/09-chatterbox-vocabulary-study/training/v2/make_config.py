"""Write src/config.py for one run. usage: python make_config.py <out> key=value ...
keys: vocab, pre_dir, out_dir, seed, lr, epochs, max_steps, save_steps, workers, preprocess(0/1)"""
import sys
a = dict(x.split("=", 1) for x in sys.argv[2:])
src = open("/workspace/k4246/config.py").read()
rep = {'new_vocab_size: int = 4246': f'new_vocab_size: int = {a.get("vocab", "4246")}',
       'preprocessed_dir = "./MyTTSDataset/preprocess_4246"': f'preprocessed_dir = "{a.get("pre_dir", "./MyTTSDataset/preprocess_4246")}"',
       'output_dir: str = "./chatterbox_output_4246"': f'output_dir: str = "{a.get("out_dir", "./chatterbox_output_4246")}"',
       'seed: int = 42': f'seed: int = {a.get("seed", "42")}',
       'learning_rate: float = 8e-5': f'learning_rate: float = {a.get("lr", "8e-5")}',
       'num_epochs: int = 3': f'num_epochs: int = {a.get("epochs", "3")}\n    max_steps: int = {a.get("max_steps", "-1")}',
       'save_steps: int = 500': f'save_steps: int = {a.get("save_steps", "500")}',
       'dataloader_num_workers: int = 8': f'dataloader_num_workers: int = {a.get("workers", "4")}',
       'preprocess = True': f'preprocess = {"True" if a.get("preprocess", "0") == "1" else "False"}'}
for k, v in rep.items():
    assert k in src, k; src = src.replace(k, v)
open(sys.argv[1], "w").write(src); print("config ->", sys.argv[1], a)
