import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# from torchvision import datasets, transforms
#
# root = "./data"
#
# mnist_train = datasets.MNIST(
#     root=root,
#     train=True,
#     download=True,
#     transform=transforms.ToTensor()
# )
#
# mnist_test = datasets.MNIST(
#     root=root,
#     train=False,
#     download=True,
#     transform=transforms.ToTensor()
# )
#
# print("MNIST downloaded to:", root)
# print("Train size:", len(mnist_train), "Test size:", len(mnist_test))


# from torchvision import datasets, transforms
#
# root = "./data"
#
# cifar10_train = datasets.CIFAR10(
#     root=root,
#     train=True,
#     download=True,
#     transform=transforms.ToTensor()
# )
#
# cifar10_test = datasets.CIFAR10(
#     root=root,
#     train=False,
#     download=True,
#     transform=transforms.ToTensor()
# )
#
# print("CIFAR-10 downloaded to:", root)
# print("Train size:", len(cifar10_train), "Test size:", len(cifar10_test))


from torchvision import datasets, transforms

root = "./data"

cifar100_train = datasets.CIFAR100(
    root=root,
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

cifar100_test = datasets.CIFAR100(
    root=root,
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

print("CIFAR-100 downloaded to:", root)
print("Train size:", len(cifar100_train), "Test size:", len(cifar100_test))
