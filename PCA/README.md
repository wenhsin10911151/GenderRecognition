# PCA使用說明
## 確保資料夾內有
'makeLabelFile.m', 'loadDataset.m', 'createFolds.m', 'fitPCA.m', 'transformPCA.m', 'cropFace.m', 以及 train ( ps.去ecourse2下載 )

## 直接執行pca.m
以下預期輸出結果:

       filename       label
    ______________    _____

    "man_10_1.png"      0  
    "man_10_2.png"      0  
    "man_11_1.png"      0  
    "man_11_2.png"      0  
    "man_12_1.png"      0  
    "man_12_2.png"      0  
    "man_13_1.png"      0  
    "man_13_2.png"      0  

    {'filename'}    {'label'}

圖片總數：200
男性數量：100
女性數量：100
Label 建立完成！

===== Stage 1: Dataset preparation =====
CSV file path:
C:\Users\lab401b\Desktop\GenderRecognition\PCA\train_labels.csv
CSV variable names:
    {'filename'}    {'label'}

       filename       label
    ______________    _____

    "man_10_1.png"      0  
    "man_10_2.png"      0  
    "man_11_1.png"      0  
    "man_11_2.png"      0  
    "man_12_1.png"      0  
    "man_12_2.png"      0  
    "man_13_1.png"      0  
    "man_13_2.png"      0  

1/200: man_10_1.png - Face cropped
2/200: man_10_2.png - Face cropped
3/200: man_11_1.png - Face cropped
4/200: man_11_2.png - Face cropped
5/200: man_12_1.png - Face cropped
6/200: man_12_2.png - Face cropped
7/200: man_13_1.png - Face cropped
8/200: man_13_2.png - Face cropped
9/200: man_14_1.png - Face cropped
10/200: man_14_2.png - Face cropped
11/200: man_15_1.png - Face cropped
12/200: man_15_2.png - Face cropped
13/200: man_16_1.png - Face cropped
14/200: man_16_2.png - Face cropped
15/200: man_17_1.png - Face cropped
16/200: man_17_2.png - Face cropped
17/200: man_18_1.png - Face cropped
18/200: man_18_2.png - Face cropped
19/200: man_19_1.png - Face cropped
20/200: man_19_2.png - Face cropped
21/200: man_1_1.png - Face cropped
22/200: man_1_2.png - Face cropped
23/200: man_20_1.png - Face cropped
24/200: man_20_2.png - Face cropped
25/200: man_21_1.png - Face cropped
26/200: man_21_2.png - Face cropped
27/200: man_22_1.png - Face cropped
28/200: man_22_2.png - Face cropped
29/200: man_23_1.png - Face cropped
30/200: man_23_2.png - Face cropped
31/200: man_24_1.png - Face cropped
32/200: man_24_2.png - Face cropped
33/200: man_25_1.png - Face cropped
34/200: man_25_2.png - Face cropped
35/200: man_26_1.png - Face cropped
36/200: man_26_2.png - Face cropped
37/200: man_27_1.png - Face cropped
38/200: man_27_2.png - Face cropped
39/200: man_28_1.png - Face cropped
40/200: man_28_2.png - Face cropped
41/200: man_29_1.png - Face cropped
42/200: man_29_2.png - Face cropped
43/200: man_2_1.png - Face cropped
44/200: man_2_2.png - Face cropped
45/200: man_30_1.png - Face cropped
46/200: man_30_2.png - Face cropped
47/200: man_31_1.png - Face cropped
48/200: man_31_2.png - Face cropped
49/200: man_32_1.png - Face cropped
50/200: man_32_2.png - Face cropped
51/200: man_33_1.png - Face cropped
52/200: man_33_2.png - Face cropped
53/200: man_34_1.png - Face cropped
54/200: man_34_2.png - Face cropped
55/200: man_35_1.png - Face cropped
56/200: man_35_2.png - Face cropped
57/200: man_36_1.png - Face cropped
58/200: man_36_2.png - Face cropped
59/200: man_37_1.png - Face cropped
60/200: man_37_2.png - Face cropped
61/200: man_38_1.png - Face cropped
62/200: man_38_2.png - Face cropped
63/200: man_39_1.png - Face cropped
64/200: man_39_2.png - Face cropped
65/200: man_3_1.png - Face cropped
66/200: man_3_2.png - Face cropped
67/200: man_40_1.png - Face cropped
68/200: man_40_2.png - Face cropped
69/200: man_41_1.png - Face cropped
70/200: man_41_2.png - Face cropped
71/200: man_42_1.png - Face cropped
72/200: man_42_2.png - Face cropped
73/200: man_43_1.png - Face cropped
74/200: man_43_2.png - Face cropped
75/200: man_44_1.png - Face cropped
76/200: man_44_2.png - Face cropped
77/200: man_45_1.png - Face cropped
78/200: man_45_2.png - Face cropped
79/200: man_46_1.png - Face cropped
80/200: man_46_2.png - Face cropped
81/200: man_47_1.png - Face cropped
82/200: man_47_2.png - Face cropped
83/200: man_48_1.png - Face cropped
84/200: man_48_2.png - Face cropped
85/200: man_49_1.png - Face cropped
86/200: man_49_2.png - Face cropped
87/200: man_4_1.png - Face cropped
88/200: man_4_2.png - Face cropped
89/200: man_50_1.png - Face cropped
90/200: man_50_2.png - Face cropped
91/200: man_5_1.png - Face cropped
92/200: man_5_2.png - Face cropped
93/200: man_6_1.png - Face cropped
94/200: man_6_2.png - Face cropped
95/200: man_7_1.png - Face cropped
96/200: man_7_2.png - Face cropped
97/200: man_8_1.png - Face cropped
98/200: man_8_2.png - Face cropped
99/200: man_9_1.png - Face cropped
100/200: man_9_2.png - Face cropped
101/200: woman_10_1.png - Face cropped
102/200: woman_10_2.png - Face cropped
103/200: woman_11_1.png - Face cropped
104/200: woman_11_2.png - Face cropped
105/200: woman_12_1.png - Face cropped
106/200: woman_12_2.png - Face cropped
107/200: woman_13_1.png - Face cropped
108/200: woman_13_2.png - Face cropped
109/200: woman_14_1.png - Face cropped
110/200: woman_14_2.png - Face cropped
111/200: woman_15_1.png - Face cropped
112/200: woman_15_2.png - Face cropped
113/200: woman_16_1.png - Face cropped
114/200: woman_16_2.png - Face cropped
115/200: woman_17_1.png - Face cropped
116/200: woman_17_2.png - Face cropped
117/200: woman_18_1.png - Face cropped
118/200: woman_18_2.png - Face cropped
119/200: woman_19_1.png - Face cropped
120/200: woman_19_2.png - Face cropped
121/200: woman_1_1.png - Face cropped
122/200: woman_1_2.png - Face cropped
123/200: woman_20_1.png - Face cropped
124/200: woman_20_2.png - Face cropped
125/200: woman_21_1.png - Face cropped
126/200: woman_21_2.png - Face cropped
127/200: woman_22_1.png - Face cropped
128/200: woman_22_2.png - Face cropped
129/200: woman_23_1.png - Face cropped
130/200: woman_23_2.png - Face cropped
131/200: woman_24_1.png - Face cropped
132/200: woman_24_2.png - Face cropped
133/200: woman_25_1.png - Face cropped
134/200: woman_25_2.png - Face cropped
135/200: woman_26_1.png - Face cropped
136/200: woman_26_2.png - Face cropped
137/200: woman_27_1.png - Face cropped
138/200: woman_27_2.png - Face cropped
139/200: woman_28_1.png - Face cropped
140/200: woman_28_2.png - Face cropped
141/200: woman_29_1.png - Face cropped
142/200: woman_29_2.png - Face cropped
143/200: woman_2_1.png - Face cropped
144/200: woman_2_2.png - Face cropped
145/200: woman_30_1.png - Face cropped
146/200: woman_30_2.png - Face cropped
147/200: woman_31_1.png - Face cropped
148/200: woman_31_2.png - Face cropped
149/200: woman_32_1.png - Face cropped
150/200: woman_32_2.png - Face cropped
151/200: woman_33_1.png - Face cropped
152/200: woman_33_2.png - Face cropped
153/200: woman_34_1.png - Face cropped
154/200: woman_34_2.png - Face cropped
155/200: woman_35_1.png - Face cropped
156/200: woman_35_2.png - Face cropped
157/200: woman_36_1.png - Face cropped
158/200: woman_36_2.png - Face cropped
159/200: woman_37_1.png - Face cropped
160/200: woman_37_2.png - Face cropped
161/200: woman_38_1.png - Face cropped
162/200: woman_38_2.png - Face cropped
163/200: woman_39_1.png - Face cropped
164/200: woman_39_2.png - Face cropped
165/200: woman_3_1.png - Face cropped
166/200: woman_3_2.png - Face cropped
167/200: woman_40_1.png - Face cropped
168/200: woman_40_2.png - Face cropped
169/200: woman_41_1.png - Face cropped
170/200: woman_41_2.png - Face cropped
171/200: woman_42_1.png - Face cropped
172/200: woman_42_2.png - Face cropped
173/200: woman_43_1.png - Face cropped
174/200: woman_43_2.png - Face cropped
175/200: woman_44_1.png - Face cropped
176/200: woman_44_2.png - Face cropped
177/200: woman_45_1.png - Face cropped
178/200: woman_45_2.png - Face cropped
179/200: woman_46_1.png - Face cropped
180/200: woman_46_2.png - Face cropped
181/200: woman_47_1.png - Face cropped
182/200: woman_47_2.png - Face cropped
183/200: woman_48_1.png - Face cropped
184/200: woman_48_2.png - Face cropped
185/200: woman_49_1.png - Face cropped
186/200: woman_49_2.png - Face cropped
187/200: woman_4_1.png - Face cropped
188/200: woman_4_2.png - Face cropped
189/200: woman_50_1.png - Face cropped
190/200: woman_50_2.png - Face cropped
191/200: woman_5_1.png - Face cropped
192/200: woman_5_2.png - Face cropped
193/200: woman_6_1.png - Face cropped
194/200: woman_6_2.png - Face cropped
195/200: woman_7_1.png - Face cropped
196/200: woman_7_2.png - Face cropped
197/200: woman_8_1.png - Face cropped
198/200: woman_8_2.png - Face cropped
199/200: woman_9_1.png - Face cropped
200/200: woman_9_2.png - Face cropped
All images processed successfully!
Image loading time: 14.8002 seconds
X: 200 x 409600, Y: 200 x 1
Male: 100, Female: 100
  Name             Size                    Bytes  Class     Attributes

  X              200x409600            327680000  single              
  Y              200x1                      1600  double              
  filenames      200x1                     14112  string              

Dataset check passed!
Mean image check passed, error = 2.68e-07

===== Stage 2: Group-based 5-fold CV =====
Fold 1: Training 160, Validation 40, Overlapping groups: 0
Fold 2: Training 160, Validation 40, Overlapping groups: 0
Fold 3: Training 160, Validation 40, Overlapping groups: 0
Fold 4: Training 160, Validation 40, Overlapping groups: 0
Fold 5: Training 160, Validation 40, Overlapping groups: 0
All folds passed!
Cross Validation folds saved!

===== Stage 4: PCA cross-validation =====

===== Processing Fold 1 =====
Training size: 160 x 20
Validation size: 40 x 20
PCA Training Time: 0.5534 seconds
Training Projection Time: 0.2396 seconds
Validation Projection Time: 0.0854 seconds

===== Processing Fold 2 =====
Training size: 160 x 20
Validation size: 40 x 20
PCA Training Time: 0.5227 seconds
Training Projection Time: 0.2373 seconds
Validation Projection Time: 0.0855 seconds

===== Processing Fold 3 =====
Training size: 160 x 20
Validation size: 40 x 20
PCA Training Time: 0.5351 seconds
Training Projection Time: 0.2432 seconds
Validation Projection Time: 0.0876 seconds

===== Processing Fold 4 =====
Training size: 160 x 20
Validation size: 40 x 20
PCA Training Time: 0.5536 seconds
Training Projection Time: 0.2440 seconds
Validation Projection Time: 0.0917 seconds

===== Processing Fold 5 =====
Training size: 160 x 20
Validation size: 40 x 20
PCA Training Time: 0.5467 seconds
Training Projection Time: 0.2464 seconds
Validation Projection Time: 0.0937 seconds
Available PCA dimensions:
     5    10    20

All CV output checks passed!

===== All requested stages completed =====
Results: C:\Users\lab401b\Desktop\GenderRecognition\PCA\results
