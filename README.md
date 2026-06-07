##SudokuNNについて

NNを用いた数独を解くモデル

##概要
数独を解くためのニューラルネットワークです。
- Code0～Code7: 試行錯誤の過程で作成した実装
- Code8: 現在の最良モデル(まだ完全に解くことはできていません)

現在の実装レベル
8割程度の確率でマスに正しい値を入れることができます。
全てのマスを正しく埋められる確率はまだ10%程度です。


## 使用データセット

学習データには Kaggle の Sudoku Dataset を使用しています。

- データセット: Sudoku Dataset
- URL: https://www.kaggle.com/datasets/rohanrao/sudoku/data
- ライセンス: CC0 1.0 Universal

データセット自体はリポジトリには含まれていません。
必要に応じて上記 URL から取得してください。