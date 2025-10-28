import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# 步骤1: 数据加载与探索 (EDA) - 理解数据分布，避免脏数据影响
train_df = pd.read_csv('train.csv')  # 假设文件路径
# print("Training data structure:", train_df.shape)  # 应为 (909, 7)
# print(train_df.head())  # 查看前5行

# 检查缺失值 - 如果有，用中位数填充（地震数据常见中位数稳健）
print("Missing Value:\n", train_df.isnull().sum())
train_df.fillna(train_df.median(numeric_only=True), inplace=True)

# 忽略id列，选择特征和标签
features = ['magnitude', 'depth', 'cdi', 'mmi', 'sig']
X = train_df[features]
y = train_df['label']  # 0-3

# 标签分布 - 检查不平衡（高警报如3可能少）
# plt.figure(figsize=(6,4))
# sns.countplot(x=y)
# plt.title('Warning Levels Distribution')
# plt.show()
print("Labels count:\n", y.value_counts())  # 如果不平衡，可考虑SMOTE，但小数据慎用以防过拟合

# 特征相关性 - 查看特征间关系（e.g., magnitude和sig可能强相关）
corr = X.corr()
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Feature Relations')
plt.show()

# 步骤2: 数据准备 - 标准化特征（随机森林不严格需要，但改善稳定性）
scaler = StandardScaler()  # 细节: 减均值除标准差，使特征在同一尺度
X_scaled = scaler.fit_transform(X)

# 分割数据: 80%训练，20%验证（小数据用交叉验证更准，但先简单分割）
X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)  # stratify保持类别比例

# 步骤3: 建模 - 使用随机森林（集成100棵树，每棵最大深度10防过拟合）
# 细节: n_estimators=100 (树多提升稳定性，但计算成本高); max_depth=10 (限深度防过拟合，小数据合适); random_state=42 (可重现)
model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, class_weight='balanced')  # class_weight处理不平衡
model.fit(X_train, y_train)

# 步骤4: 评估 - 在验证集上计算Macro-F1
y_pred = model.predict(X_val)
macro_f1 = f1_score(y_val, y_pred, average='macro')  # Macro-F1: 每个类F1平均，不偏向多数类
print("Macro-F1:", macro_f1)
print("Classification Report:\n", classification_report(y_val, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_val, y_pred))

# 交叉验证确认稳定性 - 5折CV
cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring='f1_macro')
print("5_CV Macro-F1 means:", cv_scores.mean())

# 特征重要性 - 展示模型决策细节（e.g., magnitude可能最重要）
importances = model.feature_importances_
plt.figure(figsize=(8,4))
sns.barplot(x=features, y=importances)
plt.title('feature importances')
plt.show()

# 步骤5: 预测测试集并生成提交文件
test_df = pd.read_csv('test.csv')  # 假设文件路径
X_test = test_df[features]
X_test_scaled = scaler.transform(X_test)  # 用训练集scaler变换
test_pred = model.predict(X_test_scaled)

# 生成提交文件: id和label
submission = pd.DataFrame({'id': test_df['id'], 'label': test_pred})
submission.to_csv('submission.csv', index=False)
print("Generated: submission.csv")