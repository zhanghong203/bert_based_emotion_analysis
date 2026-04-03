import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification

import config
from dataset import get_loader
from predict_taskclassfication import predict_batch


def evaluate(model, test_loader, device):
	total_count = 0
	correct_count = 0
	for inputs in tqdm(test_loader, desc='测试'):
		labels = inputs.pop('labels').tolist()
		inputs = {k: v.to(device) for k, v in inputs.items()}
		# input.shape: (batch_size, seq_len)
		batch_result = predict_batch(model, inputs)  # e.g: [0.2, 0.3, 0.4]
		for result, target in zip(batch_result, labels):
			if result == target:
				correct_count += 1
			total_count += 1
	# 计算准确度
	return correct_count / total_count


def run_evaluate():
	# 1.设备
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	# 2.数据
	dataloader = get_loader()
	# 3.模型
	model = AutoModelForSequenceClassification.from_pretrained(config.MODELS_DIR).to(device)
	# 4. 数据集
	test_loader = get_loader(train=False)
	# 5. 评估
	acc = evaluate(model, test_loader, device)
	print(f"准确率: {acc}")


if __name__ == '__main__':
	run_evaluate()
