## 基于Bert的情感分析模型

IDEA: 
1. 加载BERT
2. 添加任务头
3. 使用情感分析数据集进行微调

PROCEDURE:
1. 数据预处理
    （1）通过huggingface.datasets加载csv数据
        dataset: <class 'datasets.arrow_dataset.Dataset'>
    （2）数据过滤，去除多余列
        过滤后数据集共62773条，过滤1条
    （3）划分数据集，按照4：1划分成训练集和测试集
        采用分层抽样，需要注意转化指定列为ClassLabel类型
    （4）分词，构造数据集
    （5）保存数据集
2. 加载数据集
   （1）DataLoader
        参数：DataSet
    设定batch_size: 16
        input_ids torch.Size([16, 128]) [batch_size, max_length] 不足最大长度padding填充，超出长度截断超出部分
        token_type_ids torch.Size([16, 128]) 单句训练，id全0
        attention_mask torch.Size([16, 128]) 编码掩码使用，屏蔽padding作用
        labels torch.Size([16]) [batch_size]