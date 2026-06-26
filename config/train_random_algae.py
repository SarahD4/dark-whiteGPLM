out_dir = 'out_random_algae_biased'
eval_interval = 1000
log_interval = 10
always_save_checkpoint = False

wandb_log = True
wandb_project = 'dark-light'
wandb_entity = 'sd145-new-york-university'
wandb_run_name = 'random_algae_biased_gpt2_scratch'

dataset = 'char_random_algae_biased'
init_from = 'scratch'
gradient_accumulation_steps = 2
batch_size = 12
block_size = 1024

n_layer = 12
n_head = 12
n_embd = 768
dropout = 0.2

learning_rate = 5e-4
max_iters = 40000
lr_decay_iters = 40000
min_lr = 5e-5
beta2 = 0.99
warmup_iters = 200
