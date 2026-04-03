import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config

from src.dataset import get_loader


def predict_batch(model, inputs):
	"""
	批量预测
	:param model: 模型
	:param inputs: 输入 形状：(batch_size, seq_len)
	:return: 预测结果 形状： (batch_size)
	"""
	model.eval()
	with torch.no_grad():
		output = model(**inputs)
		logits = output.logits
	# output.shape (batch_size)
	result = torch.argmax(logits, dim=1)
	return result.tolist()


def predict(text, tokenizer, model, device):
	# 1. 处理输入
	inputs = tokenizer(text, truncation=True, padding='max_length', max_length=config.SEQ_lEN, return_tensors='pt')
	inputs = {k: v.to(device) for k, v in inputs.items()}
	batch_result = predict_batch(model, inputs)
	return batch_result[0]


def run_predict():
	# 1.设备
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	print(device)
	# 2.数据
	dataloader = get_loader()
	tokenizer = AutoTokenizer.from_pretrained('google-bert/bert-base-chinese')
	# 3.模型
	model = AutoModelForSequenceClassification.from_pretrained(config.MODELS_DIR).to(device)
	print("欢迎使用情感分析模型（输入q或者quit退出）")
	while True:
		user_input = input(">")
		if user_input in ['q', 'quit']:
			print("bye！")
			break
		if user_input.strip() == '':
			print("请输入内容")
			continue
		result = predict(user_input, tokenizer, model, device)
		if result == 1:
			print(f"正向(置信度){result}")
		else:
			print(f"负向评价{1 - result}")


if __name__ == '__main__':
	run_predict()
