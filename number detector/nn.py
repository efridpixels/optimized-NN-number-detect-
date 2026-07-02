from data import get_mnist
import numpy as np
import matplotlib.pyplot as plt

best = 0
for n in range(11, 14):
    images, labels = get_mnist()
    w_i_h = np.random.uniform(-0.5, 0.5, (n, 784))
    w_h_o = np.random.uniform(-0.5, 0.5, (10, n))
    b_i_h = np.zeros((n, 1))
    b_h_o = np.zeros((10, 1))
    
    nr_correct = 0
    epochs = 1
    learn_rate = 0.01
    
    for epoch in range(epochs):
        for img, l in zip (images, labels):
            img.shape += (1,)
            l.shape += (1,)

            #forward prop. input -> hidden
            h_pre = b_i_h + w_i_h @ img
            h = 1/(1 + np.exp(-h_pre))

         #forward prop, hidden -> output
            o_pre = b_h_o + w_h_o @ h
            o = 1 / (1+ np.exp(-o_pre))

         #cost
            e = 1/len(o) * np.sum((o-l)**2, axis = 0)
            nr_correct += int(np.argmax(o) == np.argmax(l))

            #back prop -> hidden (cost function deriv)

            
            delta_o = o-l
            w_h_o += -learn_rate * delta_o @ np.transpose(h)
            b_h_o += -learn_rate * delta_o
            #back prop -> hidden -> input (activation function deriv)
            delta_h = np.transpose(w_h_o) @ delta_o * (h *(1-h))
            w_i_h += -learn_rate * delta_h @ np.transpose(img)
            b_i_h += -learn_rate * delta_h
        
        if round((nr_correct / images.shape[0]) * 100, 2) > best:
                 best = round((nr_correct / images.shape[0]) * 100, 2)
        nr_correct = 0

print(best)

images, labels = get_mnist()
w_i_h = np.random.uniform(-0.5, 0.5, (n, 784))
w_h_o = np.random.uniform(-0.5, 0.5, (10, n))
b_i_h = np.zeros((n, 1))
b_h_o = np.zeros((10, 1))
    
nr_correct = 0
learn_rate = 0.01

epochs = 4
epochcount = 0
for epoch in range(epochs):
        for img, l in zip (images, labels):
            img.shape += (1,)
            l.shape += (1,)

            #forward prop. input -> hidden
            h_pre = b_i_h + w_i_h @ img
            h = 1/(1 + np.exp(-h_pre))

         #forward prop, hidden -> output
            o_pre = b_h_o + w_h_o @ h
            o = 1 / (1+ np.exp(-o_pre))

         #cost
            e = 1/len(o) * np.sum((o-l)**2, axis = 0)
            nr_correct += int(np.argmax(o) == np.argmax(l))

            #back prop -> hidden (cost function deriv)

            
            delta_o = o-l
            w_h_o += -learn_rate * delta_o @ np.transpose(h)
            b_h_o += -learn_rate * delta_o
            #back prop -> hidden -> input (activation function deriv)
            delta_h = np.transpose(w_h_o) @ delta_o * (h *(1-h))
            w_i_h += -learn_rate * delta_h @ np.transpose(img)
            b_i_h += -learn_rate * delta_h
        
        epochcount += 1
        if epochcount == 4:
            final = round((nr_correct / images.shape[0]) * 100, 2)
        nr_correct = 0

print(final)


# while True:
#     index = int(input("Enter a number (0 - 59999): "))
#     img = images[index]
#     plt.imshow(img.reshape(28, 28), cmap="Greys")

#     img.shape += (1,)
#     # Forward propagation input -> hidden
#     h_pre = b_i_h + w_i_h @ img.reshape(784, 1)
#     h = 1 / (1 + np.exp(-h_pre))
#     # Forward propagation hidden -> output
#     o_pre = b_h_o + w_h_o @ h
#     o = 1 / (1 + np.exp(-o_pre))