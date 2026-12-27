# `.nnckpt` 权重文件格式 v1

所有整数为无符号 little-endian，float 为 IEEE754 binary32 little-endian 位模式。

| 字段 | 宽度 | 说明 |
|---|---|---|
| magic | 8 bytes | ASCII `NNCHKPT1` |
| version | u32 | 当前为 1 |
| tensor_count | u32 | 参数字段总数 |
| 每个字段重复 tensor_count 次： | | |
| name_len | u32 | 以下名称字节数，不含结尾 0 |
| name | name_len bytes | 例如 `node0.weight`、`node1.bias` |
| rank | u32 | 1～4 |
| shape | rank × u32 | 各维元素个数 |
| element_count | u32 | 必须等于 shape 乘积 |
| data | element_count × 4 bytes | float32 参数值 |

参数按图节点顺序导出；同一上下文被多个节点共享时只记第一次出现。名称前缀是图节点索引，便于把 FC1/FC2 同名的 `weight`、`bias` 区分开。加载要求图结构、名称、rank、各维、元素数全部一致，并在临时缓冲区验证完毕后一次写入。当前不包含 Adam 的 `m/v` 状态，只保存模型参数。
