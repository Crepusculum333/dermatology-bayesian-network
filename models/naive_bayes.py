from pgmpy.models import DiscreteBayesianNetwork

from utils.preprocessing import FEATURES, TARGET
from models.parameters import learn_parameters, load_training_data, print_summary


def build_naive_network():
    edges = [(TARGET, feature) for feature in FEATURES]
    return DiscreteBayesianNetwork(edges)


def train_naive_network(training_data):
    model = build_naive_network()
    return learn_parameters(model, training_data)


def main():
    model = train_naive_network(load_training_data())
    print("Naive Bayes Network")
    print_summary(model)


if __name__ == "__main__":
    main()
