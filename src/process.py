from datasets import load_dataset, ClassLabel
from transformers import AutoTokenizer

import config


def process():
	print("开始处理数据...")
	# 读取数据
	dataset = load_dataset('csv', data_files='../data/online_shopping_10_cats.csv')['train']
	# 过滤数据
	dataset = dataset.remove_columns(['cat'])
	dataset = dataset.filter(lambda x: x['review'] is not None)
	dataset = dataset.cast_column('label', ClassLabel(names=['negative', 'positive']))
	# 只取前5000条数据
	dataset = dataset.select(range(5000))
	# 划分数据集
	dataset_dict = dataset.train_test_split(test_size=0.2, stratify_by_column='label')
	# 创建tokenizer
	tokenizer = AutoTokenizer.from_pretrained('google-bert/bert-base-chinese')

	# 构造数据集
	def batch_encode(batch):
		inputs = tokenizer(batch['review'], truncation=True, padding='max_length', max_length=config.MAX_LENGTH)
		inputs['labels'] = batch['label']
		return inputs

	dataset_dict = dataset_dict.map(batch_encode, batched=True, remove_columns=['review', 'label'])

	# 保存数据集
	dataset_dict.save_to_disk('../data/process')
	print("处理数据完成...")


if __name__ == '__main__':
	process()
