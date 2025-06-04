import nn
import numpy as np

class PerceptronModel(object):
    def __init__(self, dimensions):
        """
        Initialize a new Perceptron instance.

        A perceptron classifies data points as either belonging to a particular
        class (+1) or not (-1). `dimensions` is the dimensionality of the data.
        For example, dimensions=2 would mean that the perceptron must classify
        2D points.
        """
        self.w = nn.Parameter(1, dimensions)

    def get_weights(self):
        """
        Return a Parameter instance with the current weights of the perceptron.
        """
        return self.w

    def run(self, x):
        """
        Calculates the score assigned by the perceptron to a data point x.

        Inputs:
            x: a node with shape (1 x dimensions)
        Returns: a node containing a single number (the score)
        """
        return nn.DotProduct(x, self.w)

    def get_prediction(self, x):
        """
        Calculates the predicted class for a single data point `x`.

        Returns: 1 or -1
        """
        score = self.run(x)
        scalar_score = nn.as_scalar(score)
        return 1 if scalar_score >= 0 else -1

    def train(self, dataset):
        """
        Train the perceptron until convergence.
        """
        while True:
            num_mistakes = 0
            for x, y in dataset.iterate_once(1):
                prediction = self.get_prediction(x)
                true_label = nn.as_scalar(y)
                
                if prediction != true_label:
                    num_mistakes += 1
                    # Perceptron update rule: w = w + y * x
                    # We use w.update(direction, multiplier) where direction=x, multiplier=y
                    self.w.update(x, true_label)
            
            # If no mistakes were made, we've converged
            if num_mistakes == 0:
                break

class RegressionModel(object):
    """
    A neural network model for approximating a function that maps from real
    numbers to real numbers. The network should be sufficiently large to be able
    to approximate sin(x) on the interval [-2pi, 2pi] to reasonable precision.
    """
    def __init__(self):
        # Initialize your model parameters here
        # Input dimension is 1 (x), output dimension is 1 (y)
        self.hidden_size = 200
        
        self.W1 = nn.Parameter(1, self.hidden_size) 
        self.b1 = nn.Parameter(1, self.hidden_size) 
        
        self.W2 = nn.Parameter(self.hidden_size, self.hidden_size)
        self.b2 = nn.Parameter(1, self.hidden_size) 
        
        self.W3 = nn.Parameter(self.hidden_size, 1)
        self.b3 = nn.Parameter(1, 1)

    def run(self, x):
        """
        Runs the model for a batch of examples.

        Inputs:
            x: a node with shape (batch_size x 1)
        Returns:
            A node with shape (batch_size x 1) containing predicted y-values
        """
        # First layer: x * W1 + b1, then ReLU
        layer1 = nn.Linear(x, self.W1)
        layer1_bias = nn.AddBias(layer1, self.b1)
        layer1_relu = nn.ReLU(layer1_bias)
        
        # Second layer: hidden * W2 + b2, then ReLU
        layer2 = nn.Linear(layer1_relu, self.W2)
        layer2_bias = nn.AddBias(layer2, self.b2)
        layer2_relu = nn.ReLU(layer2_bias)
        
        # Output layer: hidden * W3 + b3
        output = nn.Linear(layer2_relu, self.W3)
        output_bias = nn.AddBias(output, self.b3)
        
        return output_bias

    def get_loss(self, x, y):
        """
        Computes the loss for a batch of examples.

        Inputs:
            x: a node with shape (batch_size x 1)
            y: a node with shape (batch_size x 1), containing the true y-values
                to be used for training
        Returns: a loss node
        """
        predicted = self.run(x)
        return nn.SquareLoss(predicted, y)

    def train(self, dataset):
        """
        Trains the model.
        """
        learning_rate = 0.02
        batch_size = 25
        
        for epoch in range(2000):  # Train for more epochs
            total_loss = 0
            num_batches = 0
            
            for x, y in dataset.iterate_once(batch_size):
                # Forward pass
                loss = self.get_loss(x, y)
                total_loss += nn.as_scalar(loss)
                num_batches += 1
                
                # Backward pass
                parameters = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
                gradients = nn.gradients(loss, parameters)
                
                # Update parameters
                for param, grad in zip(parameters, gradients):
                    param.update(grad, -learning_rate)
            
            # Print progress occasionally
            if epoch % 200 == 0:
                avg_loss = total_loss / num_batches if num_batches > 0 else 0
                print(f"Epoch {epoch}, Average Loss: {avg_loss:.6f}")
                
                # Early stopping if loss is small enough
                if avg_loss < 0.02:
                    break

class DigitClassificationModel(object):
    """
    A model for handwritten digit classification using the MNIST dataset.

    Each handwritten digit is a 28x28 pixel grayscale image, which is flattened
    into a 784-dimensional vector for the purposes of this model. Each entry in
    the vector is a floating point number between 0 and 1.

    The goal is to sort each digit into one of 10 classes (number 0 through 9).

    (See RegressionModel for more information about the APIs of different
    methods here. We recommend that you implement the RegressionModel before
    working on this part of the project.)
    """
    def __init__(self):
        # Initialize your model parameters here
        # Input: 784 features (28x28 pixels), Output: 10 classes
        self.input_size = 784
        self.hidden_size = 200
        self.output_size = 10
        
        self.W1 = nn.Parameter(self.input_size, self.hidden_size)  # 784 x hidden_size
        self.b1 = nn.Parameter(1, self.hidden_size)  # 1 x hidden_size
        
        self.W2 = nn.Parameter(self.hidden_size, self.hidden_size)  # hidden_size x hidden_size
        self.b2 = nn.Parameter(1, self.hidden_size)  # 1 x hidden_size
        
        self.W3 = nn.Parameter(self.hidden_size, self.output_size)  # hidden_size x 10
        self.b3 = nn.Parameter(1, self.output_size)  # 1 x 10

    def run(self, x):
        """
        Runs the model for a batch of examples.

        Your model should predict a node with shape (batch_size x 10),
        containing scores. Higher scores correspond to greater probability of
        the image belonging to a particular class.

        Inputs:
            x: a node with shape (batch_size x 784)
        Output:
            A node with shape (batch_size x 10) containing predicted scores
                (also called logits)
        """
        # First layer: x * W1 + b1, then ReLU
        layer1 = nn.Linear(x, self.W1)  # batch_size x hidden_size
        layer1_bias = nn.AddBias(layer1, self.b1)  # batch_size x hidden_size
        layer1_relu = nn.ReLU(layer1_bias)  # batch_size x hidden_size
        
        # Second layer: hidden * W2 + b2, then ReLU
        layer2 = nn.Linear(layer1_relu, self.W2)  # batch_size x hidden_size
        layer2_bias = nn.AddBias(layer2, self.b2)  # batch_size x hidden_size
        layer2_relu = nn.ReLU(layer2_bias)  # batch_size x hidden_size
        
        # Output layer: hidden * W3 + b3 (no activation, raw logits)
        output = nn.Linear(layer2_relu, self.W3)  # batch_size x 10
        output_bias = nn.AddBias(output, self.b3)  # batch_size x 10
        
        return output_bias

    def get_loss(self, x, y):
        """
        Computes the loss for a batch of examples.

        The correct labels `y` are represented as a node with shape
        (batch_size x 10). Each row is a one-hot vector encoding the correct
        digit class (0-9).

        Inputs:
            x: a node with shape (batch_size x 784)
            y: a node with shape (batch_size x 10)
        Returns: a loss node
        """
        predicted = self.run(x)
        return nn.SoftmaxLoss(predicted, y)

    def train(self, dataset):
        """
        Trains the model.
        """
        learning_rate = 0.1
        batch_size = 100
        
        for epoch in range(20):  # Train for multiple epochs
            total_loss = 0
            num_batches = 0
            
            for x, y in dataset.iterate_once(batch_size):
                # Forward pass
                loss = self.get_loss(x, y)
                total_loss += nn.as_scalar(loss)
                num_batches += 1
                
                # Backward pass
                parameters = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
                gradients = nn.gradients(loss, parameters)
                
                # Update parameters
                for param, grad in zip(parameters, gradients):
                    param.update(grad, -learning_rate)
            
            # Print progress occasionally
            if epoch % 5 == 0:
                avg_loss = total_loss / num_batches if num_batches > 0 else 0
                print(f"Epoch {epoch}, Average Loss: {avg_loss:.6f}")

class LanguageIDModel(object):
    """
    A model for language identification at a single-word granularity.

    (See RegressionModel for more information about the APIs of different
    methods here. We recommend that you implement the RegressionModel before
    working on this part of the project.)
    """
    def __init__(self):
        # Our dataset contains words from five different languages, and the
        # combined alphabets of the five languages contain a total of 47 unique
        # characters.
        # You can refer to self.num_chars or len(self.languages) in your code
        self.num_chars = 47
        self.languages = ["English", "Spanish", "Finnish", "Dutch", "Polish"]

        # Initialize your model parameters here
        self.hidden_size = 100
        self.num_languages = len(self.languages)
        
        self.W_x = nn.Parameter(self.num_chars, self.hidden_size)  # 47 x hidden_size
        
        self.W_h = nn.Parameter(self.hidden_size, self.hidden_size)  # hidden_size x hidden_size
        
        self.b_h = nn.Parameter(1, self.hidden_size)  # 1 x hidden_size
        
        self.W_out = nn.Parameter(self.hidden_size, self.num_languages)  # hidden_size x 5
        self.b_out = nn.Parameter(1, self.num_languages)  # 1 x 5

    def run(self, xs):
        """
        Runs the model for a batch of examples.

        Although words have different lengths, our data processing guarantees
        that within a single batch, all words will be of the same length (L).

        Here `xs` will be a list of length L. Each element of `xs` will be a
        node with shape (batch_size x self.num_chars), where every row in the
        array is a one-hot vector encoding of a character. For example, if we
        have a batch of 8 three-letter words where the last word is "cat", then
        xs[1] will be a node that contains a 1 at position (7, 0). Here the
        index 7 reflects the fact that "cat" is the last word in the batch, and
        the index 0 reflects the fact that the letter "a" is the inital (0th)
        letter of our combined alphabet for this task.

        Your model should use a Recurrent Neural Network to summarize the list
        `xs` into a single node of shape (batch_size x hidden_size), for your
        choice of hidden_size. It should then calculate a node of shape
        (batch_size x 5) containing scores, where higher scores correspond to
        greater probability of the word originating from a particular language.

        Inputs:
            xs: a list with L elements (one per character), where each element
                is a node with shape (batch_size x self.num_chars)
        Returns:
            A node with shape (batch_size x 5) containing predicted scores
                (also called logits)
        """
        batch_size = xs[0].data.shape[0]
        
        # Initialize hidden state to zeros
        h = nn.Constant(np.zeros((batch_size, self.hidden_size)))
        
        # Process each character in sequence
        for x in xs:
            # RNN step: h = ReLU(x @ W_x + h @ W_h + b_h)
            x_contribution = nn.Linear(x, self.W_x)  # batch_size x hidden_size
            h_contribution = nn.Linear(h, self.W_h)  # batch_size x hidden_size  
            combined = nn.Add(x_contribution, h_contribution)  # batch_size x hidden_size
            combined_bias = nn.AddBias(combined, self.b_h)  # batch_size x hidden_size
            h = nn.ReLU(combined_bias)  # batch_size x hidden_size
        
        # Final output layer
        output = nn.Linear(h, self.W_out)  # batch_size x 5
        output_bias = nn.AddBias(output, self.b_out)  # batch_size x 5
        
        return output_bias

    def get_loss(self, xs, y):
        """
        Computes the loss for a batch of examples.

        The correct labels `y` are represented as a node with shape
        (batch_size x 5). Each row is a one-hot vector encoding the correct
        language.

        Inputs:
            xs: a list with L elements (one per character), where each element
                is a node with shape (batch_size x self.num_chars)
            y: a node with shape (batch_size x 5)
        Returns: a loss node
        """
        predicted = self.run(xs)
        return nn.SoftmaxLoss(predicted, y)

    def train(self, dataset):
        """
        Trains the model.
        """
        learning_rate = 0.1
        batch_size = 100
        
        for epoch in range(20):
            total_loss = 0
            num_batches = 0
            
            for xs, y in dataset.iterate_once(batch_size):
                # Forward pass
                loss = self.get_loss(xs, y)
                total_loss += nn.as_scalar(loss)
                num_batches += 1
                
                # Backward pass
                parameters = [self.W_x, self.W_h, self.b_h, self.W_out, self.b_out]
                gradients = nn.gradients(loss, parameters)
                
                # Update parameters
                for param, grad in zip(parameters, gradients):
                    param.update(grad, -learning_rate)
            
            # Print progress occasionally
            if epoch % 5 == 0:
                avg_loss = total_loss / num_batches if num_batches > 0 else 0
                print(f"Epoch {epoch}, Average Loss: {avg_loss:.6f}")
