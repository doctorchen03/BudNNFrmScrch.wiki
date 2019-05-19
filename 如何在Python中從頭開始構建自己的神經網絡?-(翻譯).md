### 如何在Python中從頭開始構建自己的神經網絡([原文網址](https://towardsdatascience.com/how-to-build-your-own-neural-network-from-scratch-in-python-68998a08e4f6), 翻譯: [BEN](https://github.com/benhandsome))

> When I wrote this article a year ago, I did not expect it to be this popular. Since then, this article has been viewed more than 450,000 times, with more than 30,000 claps.It has also made it to the front page of Google, and it is among the first few search results for ‘Neural Network’. Many of you have reached out to me, and I am deeply humbled by the impact of this article on your learning journey.
> 當我一年前寫這篇文章時，我沒想到它會受歡迎。從那以後，這篇文章被觀看超過45萬次，超過30,000次拍手。它也進入了google的頭版，它是“神經網絡”的首批搜索結果之一。你們中的許多人已經聯繫過我，我對這篇文章對你們學習歷程的影響深感謙卑。

> This article also caught the eye of the editors at Packt Publishing. Shortly after this article was published, I was offered to be the sole author of the book Neural Network Projects with Python. Today, I am happy to share with you that my book has been published!
> 這篇文章也吸引了Packt Publishing的編輯們的注意。在本文發表後不久，我被提議成為“神經網絡項目與Python”一書的唯一作者。今天，我很高興與您分享我的書已經出版！

> The book is a continuation of this article, and it covers end-to-end implementation of neural network projects in areas such as face recognition, sentiment analysis, noise removal etc. Every chapter features a unique neural network architecture, including Convolutional Neural Networks, Long Short-Term Memory Nets and Siamese Neural Networks. If you’re looking to create a strong machine learning portfolio with deep learning projects, do consider getting the book!
> 本書是本文的延續，它涵蓋了人臉識別，情感分析，噪聲消除等領域中神經網絡項目的端到端實現。每一章都有一個獨特的神經網絡架構，包括卷積神經網絡，長短期記憶網和連體神經網絡。如果您希望通過深度學習項目創建強大的機器學習組合，請考慮獲取本書！

> Motivation: As part of my personal journey to gain a better understanding of Deep Learning, I’ve decided to build a Neural Network from scratch without a deep learning library like TensorFlow. I believe that understanding the inner workings of a Neural Network is important to any aspiring Data Scientist.
> 動機：作為我個人更深入了解深度學習之旅的一部分，我決定從頭開始建立一個神經網絡，而不需要像TensorFlow這樣的深度學習庫。我相信理解神經網絡的內部運作對任何有抱負的數據科學家都很重要。

> This article contains what I’ve learned, and hopefully it’ll be useful for you as well!
> 這篇文章包含了我學到的東西，希望它對你也有用！

> What’s a Neural Network?
> 甚麼是神經網絡

> Most introductory texts to Neural Networks brings up brain analogies when describing them. Without delving into brain analogies, I find it easier to simply describe Neural Networks as a mathematical function that maps a given input to a desired output
> 神經網絡的大多數介紹性文本在描述它們時都會引起大腦類比。在不深入研究大腦類比的情況下，我發現將神經網絡簡單描述為將給定輸入映射到所需輸出的數學函數更容易。

> Neural Networks consist of the following components
> 神經網絡由以下組件組成
* An input layer, x 輸入層 (X)
* An arbitrary amount of hidden layers 任意數量的隱藏層
* An output layer, ŷ 輸出層 (Y)
* A set of weights and biases between each layer, W and b 每層W和b之間的一組權重和偏差
* A choice of activation function for each hidden layer, σ. In this tutorial, we’ll use a Sigmoid activation function.為每個隱藏層選擇activation function (σ)。在本教程中，我們將使用Sigmoid activation function。

> The diagram below shows the architecture of a 2-layer Neural Network (note that the input layer is typically excluded when counting the number of layers in a Neural Network)
> 下圖顯示了2層神經網絡的體系結構（注意，在計算神經網絡中的層數時，通常會排除輸入層）
![](https://i.imgur.com/e5nA9E4.png)

> Creating a Neural Network class in Python is easy. Training the Neural Network
> 在Python中創建神經網絡類很容易。訓練神經網絡。

> The output ŷ of a simple 2-layer Neural Network is:
> 簡單的2層神經網絡的輸出y是
![](https://i.imgur.com/ihQv5uJ.png)

> You might notice that in the equation above, the weights W and the biases bare the only variables that affects the output ŷ.Naturally, the right values for the weights and biases determines the strength of the predictions. The process of fine-tuning the weights and biases from the input data is known as training the Neural Network.
> 您可能會注意到，在上面的等式中，權重W和偏差只是影響輸出的唯一變量 ŷ。當然，權重和偏差的正確值決定了預測的強度。 從輸入數據微調權重和偏差的過程稱為訓練神經網絡。

> Each iteration of the training process consists of the following steps:
> 訓練過程的每次迭代都包含以下步驟：

* Calculating the predicted output ŷ, known as feedforward 計算預測輸出ŷ，稱為feedforward
* Updating the weights and biases, known as backpropagation 更新權重和偏差，稱為backpropagation

> The sequential graph below illustrates the process.
> 下面的順序圖說明了此過程
![](https://i.imgur.com/x9eNFWi.png)

> Feedforward
> As we’ve seen in the sequential graph above, feedforward is just simple calculus and for a basic 2-layer neural network, the output of the Neural Network is:
![](https://i.imgur.com/ihQv5uJ.png)

> 正如我們在上面的順序圖中看到的，Feedforward
> 只是簡單的微積分，對於基本的2層神經網絡，神經網絡的輸出是：
![](https://i.imgur.com/ihQv5uJ.png)

> Let’s add a feedforward function in our python code to do exactly that. Note that for simplicity, we have assumed the biases to be 0. However, we still need a way to evaluate the “goodness” of our predictions (i.e. how far off are our predictions)? The Loss Function allows us to do exactly that.
> 讓我們在python代碼中添加一個feedforward函數來做到這一點。 請注意，為簡單起見，我們假設偏差為零。但是，我們仍然需要一種方法來評估我們預測的“好處”（即我們的預測有多遠）？ 損失函數允許我們做到這一點。

> Loss Function (損失函數)
> There are many available loss functions, and the nature of our problem should dictate our choice of loss function. In this tutorial, we’ll use a simple sum-of-sqaures error as our loss function.
![](https://i.imgur.com/3IECgVN.png)

> 有許多可用的損失函數，我們的問題的性質應該決定我們選擇的損失函數。 在本教程中，我們將使用簡單的sum-of-sqaures總和誤差作為我們的損失函數。
![](https://i.imgur.com/3IECgVN.png)

> That is, the sum-of-squares error is simply the sum of the difference between each predicted value and the actual value. The difference is squared so that we measure the absolute value of the difference. Our goal in training is to find the best set of weights and biases that minimizes the loss function.
> 也就是說，平方和誤差僅僅是每個預測值與實際值之差的總和。 差值是平方的，因此我們測量差值的絕對值。我們的訓練目標是找到最佳的權重和偏差集，以最大限度地減少損失函數。

> Backpropagation
> Now that we’ve measured the error of our prediction (loss), we need to find a way to propagate the error back, and to update our weights and biases. In order to know the appropriate amount to adjust the weights and biases by, we need to know the derivative of the loss function with respect to the weights and biases.
> 現在我們已經測量了我們的預測（丟失）的誤差，我們需要找到一種方法來傳播錯誤，並更新我們的權重和偏差。為了知道調整權重和偏差的適當數量，我們需要知道損失函數相對於權重和偏差的導數。

Recall from calculus that the derivative of a function is simply the slope of the function.
回想一下微積分函數的導數就是函數的斜率。
![](https://i.imgur.com/NQROg1y.png)

> If we have the derivative, we can simply update the weights and biases by increasing/reducing with it(refer to the diagram above). This is known as gradient descent. However, we can’t directly calculate the derivative of the loss function with respect to the weights and biases because the equation of the loss function does not contain the weights and biases. Therefore, we need the chain rule to help us calculate it.
> 如果我們有導數，我們可以通過增加/減少來簡單地更新權重和偏差（參見上圖）。 這被稱為梯度下降。但是，我們不能直接計算損失函數相對於權重和偏差的導數，因為損失函數的方程不包含權重和偏差。 因此，我們需要鏈規則來幫助我們計算它。
![](https://i.imgur.com/SzfQvvA.png)

> Phew! That was ugly but it allows us to get what we needed — the derivative (slope) of the loss function with respect to the weights, so that we can adjust the weights accordingly. Now that we have that, let’s add the backpropagation function into our python code. For a deeper understanding of the application of calculus and the chain rule in backpropagation, I strongly recommend this tutorial by 3Blue1Brown.
> 唷！ 這很難看，但它允許我們得到我們需要的東西 - 損失函數相對於權重的導數（斜率），這樣我們就可以相應地調整權重。現在我們有了，讓我們將反向傳播函數添加到我們的python代碼中。為了更深入地理解微積分的應用和反向傳播中的鏈規則，我強烈推薦3Blue1Brown的本教程。

> Putting it all together
> Now that we have our complete python code for doing feedforward and backpropagation, let’s apply our Neural Network on an example and see how well it does.
> 現在我們用python來做feedforward跟backpropagation, 讓我們將神經網絡應用於一個示例，看看它有多好。
![](https://i.imgur.com/hcr9R63.png)

> Our Neural Network should learn the ideal set of weights to represent this function. Note that it isn’t exactly trivial for us to work out the weights just by inspection alone.
> 我們的神經網絡應該學習理想的權重集來表示這個功能。 請注意，僅僅通過檢查來計算權重對我們來說並不是微不足道的。

> Let’s train the Neural Network for 1500 iterations and see what happens. Looking at the loss per iteration graph below, we can clearly see the loss monotonically decreasing towards a minimum. This is consistent with the gradient descent algorithm that we’ve discussed earlier.
![](https://i.imgur.com/qrbJfuL.png)

> 讓我們進行訓練神經網絡1500次，看看會發生什麼。 觀察下面的每次迭代損失圖，我們可以清楚地看到損失遞減到最小值。 這與我們之前討論過的梯度下降算法一致。
> Let’s look at the final prediction (output) from the Neural Network after 1500 iterations.
> 讓我們看一下1500次迭代後神經網絡的最終預測（輸出）。
![](https://i.imgur.com/YE9BhqR.png)

> We did it! Our feedforward and backpropagation algorithm trained the Neural Network successfully and the predictions converged on the true values. Note that there’s a slight difference between the predictions and the actual values. This is desirable, as it prevents overfitting and allows the Neural Network to generalize better to unseen data.
> 我們做到了！ 我們的前饋和後向傳播算法成功地訓練了神經網絡，並且預測收斂於真實值。請注意，預測和實際值之間存在細微差別。 這是合理的，因為它可以防止過度擬合併允許神經網絡更好地推廣到看不見的數據。

> What’s Next? Fortunately for us, our journey isn’t over. There’s still much to learn about Neural Networks and Deep Learning. For example:
> 下一步是? 對我們來說幸運的是，我們的旅程尚未結束。 關於神經網絡和深度學習還有很多東西需要學習。 例如：

* What other activation function can we use besides the Sigmoid function?除了Sigmoid function外我們還可以使用那些activation function
* Using a learning rate when training the Neural Network使用learning rate來訓練神經網絡
* Using convolutions for image classification tasks使用卷積進行圖像分類任務

> I’ll be writing more on these topics soon, so do follow me on Medium and keep and eye out for them! Final Thoughts. I’ve certainly learnt a lot writing my own Neural Network from scratch. Although Deep Learning libraries such as TensorFlow and Keras makes it easy to build deep nets without fully understanding the inner workings of a Neural Network, I find that it’s beneficial for aspiring data scientist to gain a deeper understanding of Neural Networks. This exercise has been a great investment of my time, and I hope that it’ll be useful for you as well!
> 我很快就會在這些主題上寫更多內容，所以請按照我的介紹並留意他們！ 最後的想法。我當然從頭開始學習了很多自己的神經網絡。
> 雖然像TensorFlow和Keras這樣的深度學習庫可以很容易地在不完全理解神經網絡的內部工作的情況下構建深度網絡，但我發現有利於有抱負的數據科學家更深入地了解神經網絡。這個練習是我投入的大量時間，我希望它對你也有用！

> Summary
![](https://i.imgur.com/xVsrD2r.png)









