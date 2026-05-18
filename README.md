Data attribution project on MNIST and CIFAR-10. `runMNIST.py` and `runCIFAR.py` train a small CNN, compute TracIn and influence-function scores for a test image, check the top-ranked training examples by retraining without them, and visualize gradient geometry, loss surfaces, runtime, and peak memory. The scripts also compare exact inverse Hessian-vector products with the LiSSA approximation. Output figures are saved in `results/` and `resultsCIFAR/`.

Work log:

4/14:
fixed model saving bug and researched what library to use to programatically find RAM usage, decided to use pyutils, also started learning eigenvalues/basic linear algebra

4/15:
worked on visualization code for the loss graph and geometrically show dot products to see how tracin calculates if a data point is harmful or not, just used PCA for axes to find the 2 main principal components as x and y axes

4/17:
started gradient visualization, worked mostly on normalizing the data and finding effective axes for the graph, reviewed some more linear algebra

4/21:
finishing up gradient visualization and plotting numerical points to illustrate with data how the x and y values change at specific points beyond minute differences in color,

4/23:
outlined RAM usage, began decided the list of functions to compare and turned into threads for later testing. Yet to create the actual RAM visualization and polling functionality

4/25-5/08:
created RAM visualization completely, took a lot of outside of class hours though

5/08-5/15: 
applied the file to a more complicated image recognition cifar-10 dataset, changed values and the model type to make it work and interpreted results

5/16-5/22:
worked on a kaggle competition since I finished: ROGII - Wellbore Geology Prediction. Curently in the top 30% but working on improving it

bibliography:
https://www.jmlr.org/papers/volume18/16-491/16-491.pdf (LiSSA)
