import torch
from tqdm import tqdm

from transformers import AutoModelForSequenceClassification

from dataset import get_loader
import config


def train_one_epoch(model, dataloader, optimizer, device):
	total_loss = 0
	model.train()
	for batch in tqdm(dataloader, desc='训练'):
		inputs = {k: v.to(device) for k, v in batch.items()}
		outputs = model(**inputs)
		loss = outputs.loss

		loss.backward()
		optimizer.step()
		optimizer.zero_grad()

		total_loss += loss.item()

	return total_loss / len(dataloader)


def train():
	# 1.设备
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	print(device)
	# 2.数据
	dataloader = get_loader()
	# 3.模型
	model = AutoModelForSequenceClassification.from_pretrained('google-bert/bert-base-chinese').to(device)
	# 4.优化器
	optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
	# train
	best_loss = float('inf')
	for epoch in range(config.EPOCHS):
		print(f'Epoch: {epoch + 1}')
		loss = train_one_epoch(model, dataloader, optimizer, device)
		print(f'Loss: {loss:.4f}')
		# 保存模型
		if loss < best_loss:
			best_loss = loss
			model.save_pretrained(config.MODELS_DIR)
			print("保存模型")


if __name__ == '__main__':
	train()
