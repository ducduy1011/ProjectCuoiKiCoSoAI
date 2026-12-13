from torch import no_grad
from torch.utils.data import DataLoader


"""
Functions you should use.
Please avoid importing any other functions or modules.
Your code will not pass if the gradescope autograder detects any changed imports
"""
from torch import optim, tensor
from losses import regression_loss, digitclassifier_loss, languageid_loss, digitconvolution_Loss
from torch import movedim


"""
##################
### QUESTION 1 ###
##################
"""


def train_perceptron(model, dataset):
    """
    Train the perceptron until convergence.
    You can iterate through DataLoader in order to 
    retrieve all the batches you need to train on.

    Each sample in the dataloader is in the form {'x': features, 'label': label} where label
    is the item we need to predict based off of its features.
    """
    with no_grad():
        dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
        while True:
            mistakes = 0
            for batch in dataloader:
                x, label = batch['x'], batch['label']
                if model.get_prediction(x) != label.item():
                    model.get_weights().add_(label * x)
                    mistakes += 1
            if mistakes == 0:
                return


def train_regression(model, dataset):
    """
    Trains the model.

    In order to create batches, create a DataLoader object and pass in `dataset` as well as your required 
    batch size. You can look at PerceptronModel as a guideline for how you should implement the DataLoader

    Each sample in the dataloader object will be in the form {'x': features, 'label': label} where label
    is the item we need to predict based off of its features.

    Inputs:
        model: Pytorch model to use
        dataset: a PyTorch dataset object containing data to be trained on
        
    """
    model.train()
    dataloader = DataLoader(dataset, batch_size=50, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.003)
    for epoch in range(2000):
        for batch in dataloader:
            optimizer.zero_grad()
            loss = regression_loss(model(batch['x']), batch['label'])
            loss.backward()
            optimizer.step()
        with no_grad():
            total = sum(regression_loss(model(batch['x']), batch['label']).item()
                        * len(batch['x']) for batch in dataloader) / len(dataset)
        if total <= 0.005:
            print(f'Regression: epoch {epoch + 1}, MSE {total:.6f}')
            return
    raise RuntimeError('Regression did not reach the training loss target.')


def train_digitclassifier(model, dataset):
    """
    Trains the model.
    """
    model.train()
    dataloader = DataLoader(dataset, batch_size=100, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    best_accuracy, best_weights = -1, None
    for epoch in range(20):
        for batch in dataloader:
            optimizer.zero_grad()
            loss = digitclassifier_loss(model(batch['x']), batch['label'])
            loss.backward()
            optimizer.step()
        model.eval()
        with no_grad():
            accuracy = dataset.get_validation_accuracy()
        print(f'Digits: epoch {epoch + 1}, validation accuracy {accuracy:.2%}')
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_weights = {name: value.detach().clone()
                            for name, value in model.state_dict().items()}
        if epoch >= 4 and best_accuracy >= 0.982:
            break
        model.train()
    model.load_state_dict(best_weights)
    model.eval()


def train_languageid(model, dataset):
    """
    Trains the model.

    Note that when you iterate through dataloader, each batch will returned as its own vector in the form
    (batch_size x length of word x self.num_chars). However, in order to run multiple samples at the same time,
    get_loss() and run() expect each batch to be in the form (length of word x batch_size x self.num_chars), meaning
    that you need to switch the first two dimensions of every batch. This can be done with the movedim() function 
    as follows:

    movedim(input_vector, initial_dimension_position, final_dimension_position)

    For more information, look at the pytorch documentation of torch.movedim()
    """
    model.train()
    dataloader = DataLoader(dataset, batch_size=100, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    best_accuracy, best_weights = -1, None
    for epoch in range(30):
        for batch in dataloader:
            xs = movedim(batch['x'], 0, 1)
            optimizer.zero_grad()
            loss = languageid_loss(model(xs), batch['label'])
            loss.backward()
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.clamp_(-5, 5)
            optimizer.step()
        model.eval()
        with no_grad():
            correct, total = 0, 0
            # The framework's get_validation_accuracy() mistakenly defaults to
            # the test split. Use only the actual development split here.
            for start, end in dataset.dev_buckets:
                xs, labels = dataset._encode(dataset.dev_x[start:end],
                                             dataset.dev_y[start:end])
                correct += (model(xs).argmax(dim=1)
                            == labels.argmax(dim=1)).sum().item()
                total += len(labels)
            accuracy = correct / total
        print(f'Languages: epoch {epoch + 1}, validation accuracy {accuracy:.2%}')
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_weights = {name: value.detach().clone()
                            for name, value in model.state_dict().items()}
        if epoch >= 9 and best_accuracy >= 0.86:
            break
        model.train()
    model.load_state_dict(best_weights)
    model.eval()



def Train_DigitConvolution(model, dataset):
    """
    Trains the model.
    """
    model.train()
    dataloader = DataLoader(dataset, batch_size=20, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(60):
        total_loss = 0.0
        for batch in dataloader:
            optimizer.zero_grad()
            loss = digitconvolution_Loss(model(batch['x']), batch['label'])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch['x'])
        if total_loss / len(dataset) <= 0.02:
            break
    model.eval()
