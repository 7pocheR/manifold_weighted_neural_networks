# Third-party code and data

## nanoGPT and GPT-2

The language-model implementation and OpenWebText preparation follow conventions from [nanoGPT](https://github.com/karpathy/nanoGPT), by Andrej Karpathy. The nanoGPT MIT license and copyright notice are preserved in [licenses/nanoGPT-MIT.txt](licenses/nanoGPT-MIT.txt). GPT-2 supplies the architecture/tokenizer conventions; see [Radford et al. (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).

## Datasets

CIFAR-10 was created by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton. Data are obtained separately through torchvision. See the [dataset page and citation](https://www.cs.toronto.edu/~kriz/cifar.html).

OpenWebText was created by Aaron Gokaslan and Vanya Cohen. See the [corpus page](https://skylion007.github.io/OpenWebTextCorpus/). The creators license the corpus packaging under CC0 and explicitly do not claim ownership of the underlying text. This repository provides preparation code and does not distribute the corpus.

The MIT license for this repository covers its code, not the underlying datasets. Dependencies retain their respective licenses.
