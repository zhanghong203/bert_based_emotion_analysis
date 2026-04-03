from datasets import load_from_disk
from torch.utils.data import DataLoader

import config


def get_loader(train=True):
	path = '../data/process/' + ('train' if train else 'test')
	dataset = load_from_disk(path)
	dataset.set_format('torch')
	return DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True)


if __name__ == '__main__':
	train_loader = get_loader(train=True)
	test_loader = get_loader(train=False)
	print(len(train_loader))
	print(len(test_loader))

	for batch in train_loader:
		for k, v in batch.items():
			print(k, v.shape)
		break