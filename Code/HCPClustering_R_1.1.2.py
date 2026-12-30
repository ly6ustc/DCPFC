import os
import timeit
import scipy
from scipy.stats import pearsonr
import _pickle as cPickle
import gzip
import theano
import theano.tensor as T
import matplotlib.pyplot as plt
from theano.tensor.shared_randomstreams import RandomStreams
from sklearn.preprocessing import normalize
from cluster_acc import acc
from sklearn import metrics
from sklearn.cluster import KMeans
from Theano_example_code.dA import dA
from sklearn.preprocessing import scale, normalize
from importlib import reload
import gzip
import _pickle as cPickle
import sys
import numpy
from sklearn.cluster import KMeans,SpectralClustering,AgglomerativeClustering
from sklearn import metrics
from cluster_acc import acc
import scipy.io as scio
import torch
import torch.nn.functional as F
import nibabel as nib
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist
from scipy.sparse.csgraph import connected_components
from math import *

THEANO_FLAGS='device=cuda,floatX=float32'

reload(sys)

floatX = theano.config.floatX='float32'

data=scio.loadmat("../test/993space_R")
spacedata = data['space']
#spacecenters=spacecenter(mylabels,spacedata)

def spacecenter(mylabels,spacedata,n_clusters):
    for i in range(0,n_clusters):
        sum=0;
        ave=[]
        count=0
        for j in range(0,len(spacedata)):
            if mylabels[j]==i:
                sum=sum+spacedata[j]
                count=count+1
        ave.append(sum/count)
        print('a')
    return ave

def extract_para(model):
    return [model['encoder.0.weight'],model['encoder.0.bias']],\
        [model['decoder.0.weight'],model['decoder.0.bias']]

class dA2(dA):
    # overload the original function in dA class
    # using the ReLU nonlinearity
    def __init__(
        self,
        numpy_rng,
        theano_rng=None,
        input=None,
        n_visible=400,
        n_hidden=500,
        W=None,
        bhid=None,
        bvis=None
    ):
        """
        Initialize the dA2 class by specifying the number of visible units (the
        dimension d of the input ), the number of hidden units ( the dimension
        d' of the latent or hidden space ) and the corruption level. The
        constructor also receives symbolic variables for the input, weights and
        bias.

        :type numpy_rng: numpy.random.RandomState
        :param numpy_rng: number random generator used to generate weights

        :type theano_rng: theano.tensor.shared_randomstreams.RandomStreams
        :param theano_rng: Theano random generator; if None is given one is
                     generated based on a seed drawn from `rng`

        :type input: theano.tensor.TensorType
        :param input: a symbolic description of the input or None for
                      standalone dA

        :type n_visible: int
        :param n_visible: number of visible units

        :type n_hidden: int
        :param n_hidden:  number of hidden units

        :type W: theano.tensor.TensorType
        :param W: Theano variable pointing to a set of weights that should be
                  shared belong the dA and another architecture; if dA should
                  be standalone set this to None

        :type bhid: theano.tensor.TensorType
        :param bhid: Theano variable pointing to a set of biases values (for
                     hidden units) that should be shared belong dA and another
                     architecture; if dA should be standalone set this to None

        :type bvis: theano.tensor.TensorType
        :param bvis: Theano variable pointing to a set of biases values (for
                     visible units) that should be shared belong dA and another
                     architecture; if dA should be standalone set this to None

        :type gamma: theano.tensor.TensorType
        :param gamma: Tensor variable for implementing batch normalization

        :type beta: theano.tensor.TensorType
        :param beta: Tensor variabnetworkle for implementing batch normalization

        """
        self.n_visible = n_visible
        self.n_hidden = n_hidden

        # create a Theano random generator that gives symbolic random values
        if not theano_rng:
            theano_rng = RandomStreams(numpy_rng.randint(2 ** 30))

        # note : W' was written as `W_prime` and b' as `b_prime`
        if W is None:

            initial_W = numpy.asarray(
                1 / numpy.sqrt(self.n_visible) *
                numpy.float32(numpy.random.randn(n_visible, n_hidden))

            )
        else:
            initial_W = W
        W = theano.shared(value=initial_W, name='W', borrow=True)

        if bvis is None:
            bvis = theano.shared(
                value=numpy.zeros(
                    n_visible,
                    dtype=floatX
                ),
                borrow=True
            )
        else:
            bvis = theano.shared(
                value=bvis,
                borrow=True
            )

        if bhid is None:
            bhid = theano.shared(
                value=numpy.zeros(
                    n_hidden,
                    dtype=floatX
                ),
                name='b',
                borrow=True
            )
        else:
            bhid = theano.shared(
                value=bhid,
                name='b',
                borrow=True
            )

        self.W = W
        # b corresponds to the bias of the hidden
        self.b = bhid
        # b_prime corresponds to the bias of the visible
        self.b_prime = bvis
        # tied weights, therefore W_prime is W transpose
        self.W_prime = self.W.T
        self.theano_rng = theano_rng
        # if no input is given, generate a variable representing the input
        if input is None:
            # we use a matrix because we expect a minibatch of several
            # examples, each example being a row
            self.x = T.dmatrix(name='input')
        else:
            self.x = input

        self.bias = [self.b, self.b_prime]
#        self.params = [self.W, self.b, self.b_prime]
        # delta is a temporary variable for implementing the momentum method
        self.delta_W = theano.shared(value=numpy.zeros((n_visible, n_hidden),
                                                       dtype=floatX),
                                     borrow=True)
        self.delta_bias = [theano.shared(value=numpy.zeros(n_hidden,
                                                           dtype=floatX),
                                         borrow=True),
                           theano.shared(value=numpy.zeros(n_visible,
                                                           dtype=floatX),
                                         borrow=True)]

    def get_hidden_values(self, input):
        """ Computes the values of the hidden layer """

        linear = T.dot(input, self.W) + self.b
#        drop_linear = drop(self.theano_rng, linear, 0.2)

        return T.nnet.relu(linear)

    def get_reconstructed_input(self, hidden):
        """Computes the reconstructed input given the values of the
        hidden layer

        """
        return T.nnet.relu(T.dot(hidden, self.W_prime) + self.b_prime)

    def get_cost_updates(self, corruption_level, learning_rate, mu):
        """ This function computes the cost and the updates for one trainng
        step of the dA """

        tilde_x = self.get_corrupted_input(self.x, corruption_level)
        y = self.get_hidden_values(tilde_x)
        z = self.get_reconstructed_input(y)

        L = T.sum(T.pow(self.x - z, 2))
#        cost = L
        cost = 0.5 * 1/self.x.shape[0] * L
        # compute the gradients of the cost of the `dA` with respect
        # to its parameters
        gparams_W = T.grad(cost, self.W)
        gparams_bias = T.grad(cost, self.bias)
        # generate the list of updates
        updates = []
        # update weights
        updates.append((self.delta_W,
                        mu * self.delta_W - learning_rate * gparams_W))
#        updates.append((self.W, self.W + mu*mu*self.delta_W -
#                        (1+mu) * learning_rate * gparams_W))
        updates.append((self.W, self.W + self.delta_W))
        # update biases, 2*learning_rate

        for bias, delta, gparam in zip(self.bias,
                                       self.delta_bias, gparams_bias):
            updates.append((delta, mu*delta - 2 * learning_rate * gparam))
#            updates.append((bias, bias + mu*mu*delta -
#                            (1+mu) * 2 * learning_rate * gparam))
            updates.append((bias, bias + delta))

        return (cost, updates)


class dA_linear_hidden(dA2):

    def get_hidden_values(self, input):
        """
        Computes the values of the hidden layer
        Removed the nonlinearity

        """
        return T.dot(input, self.W) + self.b


class dA_linear_out(dA2):

    def get_reconstructed_input(self, hidden):
        """Computes the reconstructed input given the values of the
        hidden layer

        """
        return T.dot(hidden, self.W_prime) + self.b_prime

def load_data_shared(dataset, batch_size):
    """

    Load the dataset and save it as shared-variable to be used by Theano

    """

    path = '../CODE/NYUCORRS1left/'
    mytrain_y = numpy.load(path + "Truelabel.npy")#truelabels
    mytrain=numpy.array([]);
    for i in range(batch_num):
        mytrain=numpy.hstack((mytrain,mytrain_y))
    data = scio.loadmat(dataset)
    FC1 = data['FC']
    FC = torch.from_numpy(FC1)

    #with gzip.open(dataset, 'rb') as f:
        #train_x, train_y = cPickle.load(f,encoding='iso-8859-1')
    train_x=FC1
    train_y=mytrain
    N = train_x.shape[0] - train_x.shape[0] % batch_size
    train_x = train_x[0: N]
    train_y = train_y[0: N]

    # shuffling
    #numpy.random.seed(0)
    #idx = numpy.random.permutation(N)
    #train_x = train_x[idx] * 5.1  # for MNIST
#    train_x = normalize(train_x)
#    train_x = train_x
    #train_y = train_y[idx]

    # change sparse matrix into full, to be compatible with CUDA and Theano
    if scipy.sparse.issparse(train_x):
        train_x = train_x.toarray()
    if train_x.dtype != 'float32':
        train_x = train_x.astype(numpy.float32)
    if train_y.dtype != 'int32':
        train_y = train_y.astype(numpy.int32)
    if train_y.ndim > 1:
        train_y = numpy.squeeze(train_y)

    data_x, data_y = shared_dataset((train_x, train_y))
    rval = [(data_x, data_y), 0, 0]
    return rval


def load_data_shared2(dataset, batch_size,batch_num):
    """

    Load the dataset and save it as shared-variable to be used by Theano

    """

    path = '../CODE/NYUCORRS1left/'
    mytrain_y = numpy.load(path + "Truelabel.npy")#truelabels
    mytrain=numpy.array([]);
    for i in range(batch_num):
        mytrain=numpy.hstack((mytrain,mytrain_y))
    data = scio.loadmat(dataset)
    FC1 = data['FC']
    FC = FC1[0, 0]
    for i in range(1, batch_num):#+1
        FC = numpy.vstack((FC, FC1[0, i]))

    #with gzip.open(dataset, 'rb') as f:
        #train_x, train_y = cPickle.load(f,encoding='iso-8859-1')
    train_x=FC
    train_y=mytrain
    N = train_x.shape[0] - train_x.shape[0] % batch_size
    train_x = train_x[0: N]
    train_y = train_y[0: N]

    # shuffling
    #numpy.random.seed(0)
    #idx = numpy.random.permutation(N)
    #train_x = train_x[idx] * 5.1  # for MNIST
#    train_x = normalize(train_x)
#    train_x = train_x
    #train_y = train_y[idx]

    # change sparse matrix into full, to be compatible with CUDA and Theano
    if scipy.sparse.issparse(train_x):
        train_x = train_x.toarray()
    if train_x.dtype != 'float32':
        train_x = train_x.astype(numpy.float32)
    if train_y.dtype != 'int32':
        train_y = train_y.astype(numpy.int32)
    if train_y.ndim > 1:
        train_y = numpy.squeeze(train_y)

    data_x, data_y = shared_dataset((train_x, train_y))
    rval = [(data_x, data_y), 0, 0]
    return rval

def load_data_shared3(dataset, batch_size,batch_num):
    """

    Load the dataset and save it as shared-variable to be used by Theano

    """

    path = '../CODE/NYUCORRS1left/'
    mytrain_y = numpy.load(path + "Truelabel.npy")#truelabels
    mytrain=numpy.array([]);
    for i in range(batch_num):
        mytrain=numpy.hstack((mytrain,mytrain_y))
    data = scio.loadmat(dataset)
    FC1 = data['FC']
    FC = FC1[0, 0]
    for i in range(1, batch_num):#+1
        FC = numpy.vstack((FC, FC1[0, i]))

    #with gzip.open(dataset, 'rb') as f:
        #train_x, train_y = cPickle.load(f,encoding='iso-8859-1')
    train_x=FC
    train_y=mytrain
    N = train_x.shape[0] - train_x.shape[0] % batch_size
    train_x = train_x[0: N]
    train_y = train_y[0: N]

    # shuffling
    #numpy.random.seed(0)
    #idx = numpy.random.permutation(N)
    #train_x = train_x[idx] * 5.1  # for MNIST
#    train_x = normalize(train_x)
#    train_x = train_x
    #train_y = train_y[idx]

    # change sparse matrix into full, to be compatible with CUDA and Theano
    if scipy.sparse.issparse(train_x):
        train_x = train_x.toarray()
    if train_x.dtype != 'float32':
        train_x = train_x.astype(numpy.float32)
    if train_y.dtype != 'int32':
        train_y = train_y.astype(numpy.int32)
    if train_y.ndim > 1:
        train_y = numpy.squeeze(train_y)

    data_x, data_y = shared_dataset((train_x, train_y))
    rval = [(data_x, data_y), 0, 0]
    return rval

def shared_dataset(data_xy, borrow=True):
        """ Function that loads the dataset into shared variables

        The reason we store our dataset in shared variables is to allow
        Theano to copy it into the GPU memory (when code is run on GPU).
        Since copying data into the GPU is slow, copying a minibatch everytime
        is needed (the default behaviour if the data is not in a shared
        variable) would lead to a large decrease in performance.
        """
        data_x, data_y = data_xy
        shared_x = theano.shared(numpy.asarray(data_x,
                                               dtype=floatX),
                                 borrow=borrow)
        shared_y = theano.shared(numpy.asarray(data_y,
                                               dtype=floatX),
                                 borrow=borrow)
        # When storing data on the GPU it has to be stored as floats
        # therefore we will store the labels as ``floatX`` as well
        # (``shared_y`` does exactly that). But during our computations
        # we need them as ints (we use labels as index, and if they are
        # floats it doesn't make sense) therefore instead of returning
        # ``shared_y`` we will have to cast it to int. This little hack
        # lets ous get around this issue
        # return shared_x, T.cast(shared_y, 'int32')
        return shared_x, shared_y

class SdC(object):
    """

    class SdC, main class for deep-clustering network, constructed by stacking multiple dA2 layers.

    It is possilbe to initialize the network with a saved network trained before, just pass the network parameters
    to Param_init. This facilites parameter tuning for the optimization part, by avoiding performing pre-training
    every time.

    """

    def __init__(
        self,
        numpy_rng,
        theano_rng=None,
        input = None,
        n_ins=400,
        lbd = 1,
        beta = 10,
        spaceweight=0,
        groupweight=0,
        hidden_layers_sizes=[256,128,64,32],
        corruption_levels=[0, 0, 0],
        Param_init = None
    ):
#        self.sigmoid_layers = []
        self.dA_layers = []
        self.W = []
        self.bias = []
        self.n_layers = len(hidden_layers_sizes)
        self.lbd = lbd
        self.beta = beta
        self.spaceweight=spaceweight
        self.groupweight=groupweight
        self.delta_W = []
        self.delta_bias = []

        assert self.n_layers > 0

        if not theano_rng:
            theano_rng = RandomStreams(numpy_rng.randint(2 ** 30))
        if input is None:  # the data is presented as rasterized images
            self.x = T.matrix('x')
        else:
            self.x = input

        self.y = T.ivector('y')  # the labels are presented as 1D vector of
        n_layers = len(hidden_layers_sizes)
        for i in range(self.n_layers):
            # the size of the input is either the number of hidden units of
            # the layer below or the input size if we are on the first layer
            if i == 0:
                input_size = n_ins
            else:
                input_size = hidden_layers_sizes[i - 1]

            # the input to this layer is either the activation of the hidden
            # layer below or the input of the SdA if you are on the first
            # layer
            if i == 0:
                layer_input = self.x
            else:
                layer_input = self.dA_layers[-1].get_hidden_values(
                                                self.dA_layers[-1].x)

            if i == self.n_layers - 1:
                layer_type = dA_linear_hidden
            elif i == 0:
                layer_type = dA_linear_out
            else:
                layer_type = dA2

            if Param_init is None:
                dA_layer = layer_type(numpy_rng=numpy_rng,
                                      theano_rng=theano_rng,
                                      input=layer_input,
                                      n_visible=input_size,
                                      n_hidden=hidden_layers_sizes[i])
            else:
                dA_layer = layer_type(numpy_rng=numpy_rng,
                                      theano_rng=theano_rng,
                                      input=layer_input,
                                      n_visible=input_size,
                                      n_hidden=hidden_layers_sizes[i],
                                      W=Param_init[i],
                                      bhid=Param_init[n_layers + 2*i],
                                      bvis=Param_init[n_layers + 2*i + 1]
                                      )

#                dA_layer = layer_type(numpy_rng=numpy_rng,
#                                      theano_rng=theano_rng,
#                                      input=layer_input,
#                                      n_visible=input_size,
#                                      n_hidden=hidden_layers_sizes[i],
#                                      W=Param_init[5*i],
#                                      bhid=Param_init[5*i+1],
#                                      bvis=Param_init[5*i+2])

            self.dA_layers.append(dA_layer)

            # single element, cannot use list.extend()
            self.W.append(dA_layer.W)
            self.bias.extend(dA_layer.bias)

            self.delta_W.append(dA_layer.delta_W)
            self.delta_bias.extend(dA_layer.delta_bias)

    def get_output(self):
        # return self.sigmoid_layers[-1].output
        return self.dA_layers[-1].get_hidden_values(self.dA_layers[-1].x)

    def get_network_reconst(self):
        reconst = self.get_output()
        for da in reversed(self.dA_layers):
            reconst = da.get_reconstructed_input(reconst)
#        for da in reversed(self.dA_layers):
#            reconst = T.nnet.relu(T.dot(reconst, da.W_prime) + da.b_prime)

        return reconst

    def get_center_reconst(self,reconst):
        for da in reversed(self.dA_layers):
            reconst = da.get_reconstructed_input(reconst)
        return reconst

    def finetune_cost_updates(self, center, mu ,spacecenter_shared, spacedata,learning_rate):
        # defer implementation to subclass
        pass

#    def finetune_cost_updates(self, center, mu, learning_rate):
#        """ This function computes the cost and the updates ."""
#
#        # note : we sum over the size of a datapoint; if we are using
#        #        minibatches, L will be a vector, withd one entry per
#        #        example in minibatch
#        network_output = self.get_output()
#        temp = T.pow(center - network_output, 2)
#
#        L =  T.sum(temp, axis=1)
#        # Add the network reconstruction error
#        z = self.get_network_reconst()
#        reconst_err = T.sum(T.pow(self.x - z, 2), axis = 1)
#        L = self.beta*L + self.lbd*reconst_err
#
#        cost1 = T.mean(L)
#        cost2 = self.lbd*T.mean(reconst_err)
#        cost3 = cost1 - cost2
#
#        # compute the gradients of the cost of the `dA` with respect
#        # to its parameters
#        gparams = T.grad(cost1, self.params)
#        # generate the list of updates
#        updates = []
#        grad_values = []
#        param_norm = []
#        for param, delta, gparam in zip(self.params, self.delta, gparams):
#            updates.append( (delta, mu*delta - learning_rate * gparam) )
#            updates.append( (param, param + mu*mu*delta - (1+mu)*learning_rate*gparam ))
#            grad_values.append(gparam.norm(L=2))
#            param_norm.append(param.norm(L=2))
#
#        grad_ = T.stack(*grad_values)
#        param_ = T.stack(*param_norm)
#        return ((cost1, cost2, cost3, grad_, param_), updates)

    def pretraining_functions(self, train_set_x, batch_size):
        ''' Generates a list of functions, each of them implementing one
        step in trainnig the dA corresponding to the layer with same index.
        The function will require as input the minibatch index, and to train
        a dA you just need to iterate, calling the corresponding function on
        all minibatch indexes.

        :type train_set_x: theano.tensor.TensorType
        :param train_set_x: Shared variable that contains all datapoints used
                            for training the dA

        :type batch_size: int
        :param batch_size: size of a [mini]batch

        :type mu: float
        :param mu: extrapolation parameter used for implementing Nesterov-type acceleration

        '''

        # index to a [mini]batch
        index = T.lscalar('index')  # index to a minibatch
        corruption_level = T.scalar('corruption')  # % of corruption to use
        learning_rate = T.scalar('lr')  # learning rate to use
        mu = T.scalar('mu')
        # begining of a batch, given `index`
        batch_begin = index * batch_size
        # ending of a batch given `index`
        batch_end = batch_begin + batch_size

        pretrain_fns = []
        for dA_ins in self.dA_layers:
            # get the cost and the updates list
            cost, updates = dA_ins.get_cost_updates(corruption_level,
                                                    learning_rate, mu)
            # compile the theano function
            fn = theano.function(
                inputs=[
                    index,
                    theano.In(corruption_level),
                    theano.In(learning_rate),
                    theano.In(mu)
                ],
                outputs=cost,
                updates=updates,
                givens={
                    self.x: train_set_x[batch_begin: batch_end]
                },
                on_unused_input='ignore'
            )
            # append `fn` to the list of functions
            pretrain_fns.append(fn)

        return pretrain_fns

    def build_pretrain_functions(self, datasets, batch_size, mu, learning_rate):
        '''Generates a function `train` that implements one step of
        finetuning, a function `validate` that computes the error on
        a batch from the validation set, and a function `test` that
        computes the error on a batch from the testing set

        :type datasets: list of pairs of theano.tensor.TensorType
        :param datasets: It is a list that contain all the datasets;
                         the has to contain three pairs, `train`,
                         `valid`, `test` in this order, where each pair
                         is formed of two Theano variables, one for the
                         datapoints, the other for the labels

        :type centers: numpy ndarray
        :param centers: the centroids corresponding to each data sample in the minibatch

        :type batch_size: int
        :param batch_size: size of a minibatch

        :type mu: float
        :param mu: extrapolation parameter used for implementing Nesterov-type acceleration

        :type learning_rate: float
        :param learning_rate: learning rate used during finetune stage

        '''

        (train_set_x, train_set_y) = datasets[0]

        index = T.lscalar('index')  # index to a [mini]batch
        minibatch = T.fmatrix('minibatch')

        # compute the gradients with respect to the model parameters
        cost, updates = self.pretrain_cost_updates(
        mu,
        learning_rate=learning_rate
        )
        minibatch = train_set_x[
                    index * batch_size: (index + 1) * batch_size
                ]

        pretrain_fn = theano.function(
            inputs=[index],
            outputs=cost,#####
            updates=updates,
            givens={
                self.x: minibatch
            },
            name='pretrain',
        )
        return pretrain_fn

    def build_finetune_functions(self, datasets, centers, batch_size, mu, learning_rate,spacecenter_shared,spacedata,group_cost,space_cost):
        '''Generates a function `train` that implements one step of
        finetuning, a function `validate` that computes the error on
        a batch from the validation set, and a function `test` that
        computes the error on a batch from the testing set

        :type datasets: list of pairs of theano.tensor.TensorType
        :param datasets: It is a list that contain all the datasets;
                         the has to contain three pairs, `train`,
                         `valid`, `test` in this order, where each pair
                         is formed of two Theano variables, one for the
                         datapoints, the other for the labels

        :type centers: numpy ndarray
        :param centers: the centroids corresponding to each data sample in the minibatch

        :type batch_size: int
        :param batch_size: size of a minibatch

        :type mu: float
        :param mu: extrapolation parameter used for implementing Nesterov-type acceleration

        :type learning_rate: float
        :param learning_rate: learning rate used during finetune stage

        '''

        (train_set_x, train_set_y) = datasets[0]

        index = T.lscalar('index')  # index to a [mini]batch
        minibatch = T.fmatrix('minibatch')

        # compute the gradients with respect to the model parameters
        cost, updates ,network_output= self.finetune_cost_updates(
        centers,#584*32
        mu,
        spacecenter_shared,#584*3
        spacedata,#584*3
        group_cost,
        space_cost,
        learning_rate=learning_rate
        )
        minibatch = train_set_x[
                    index * batch_size: (index + 1) * batch_size
                ]



        train_fn = theano.function(
            inputs=[index],
            outputs=cost,#####
            updates=updates,
            givens={
                self.x: minibatch
            },
            name='train',
        )
        return train_fn

class SdC_KM(SdC):
    """
    This class implements DCN with K-means clustering model

    """
    def pretrain_cost_updates(self,  mu, learning_rate):
        """ This function computes the cost and the updates ."""

        # note : we sum over the size of a datapoint; if we are using
        #        minibatches, L will be a vector, withd one entry per
        #        example in minibatch
        # L=T.sum(T.pow(center-network_output,2),axis=1)
        # Add the network reconstruction error
        z = self.get_network_reconst()
        reconst_err = T.sum(T.pow(self.x - z, 2), axis=1)
        # spacecenters = spacecenter(mylabels, spacedata)
        # spacelosses.append(mseloss(spacedata, spacecenters))
        L= self.lbd*reconst_err   # errors

        cost1 = T.mean(L)
        #        for W in self.W:
        #            cost1 += T.sum(W ** 2)  # weight decay
        # compute the gradients of the cost of the `dA` with respect
        # to its parameters
        gparams_W = T.grad(cost1, self.W)
        gparams_bias = T.grad(cost1, self.bias)
        # generate the list of updates
        updates = []
        #        grad_values = []
        #        param_norm = []
        # update weights
        for param, delta, gparam in zip(self.W, self.delta_W, gparams_W):
            updates.append((delta, mu * delta - learning_rate * gparam))
            updates.append((param, param + mu * mu * delta -
                            (1 + mu) * learning_rate * gparam))
        #            grad_values.append(gparam.norm(L=2))
        #            param_norm.append(param.norm(L=2))
        # update biases
        for param, delta, gparam in zip(self.bias,
                                        self.delta_bias, gparams_bias):
            updates.append((delta, mu * delta - 2 * learning_rate * gparam))
            updates.append((param, param + mu * mu * delta -
                            (1 + mu) * 2 * learning_rate * gparam))
        #            grad_values.append(gparam.norm(L=2))
        #            param_norm.append(param.norm(L=2))

        #        grad_ = T.stack(*grad_values)
        #        param_ = T.stack(*param_norm)
        return ((cost1), updates)

    def finetune_cost_updates(self, center, mu ,spacecenter,spacedata ,group_cost, space_cost,learning_rate):
        """ This function computes the cost and the updates ."""

        # note : we sum over the size of a datapoint; if we are using
        #        minibatches, L will be a vector, withd one entry per
        #        example in minibatch
        network_output = self.get_output()#584*32
        temp = T.pow(center - network_output, 2)
        L = T.sum(temp, axis=1)
        #L=T.sum(T.pow(center-network_output,2),axis=1)
        # Add the network reconstruction error
        z = self.get_network_reconst()
        reconst_err = T.sum(T.pow(self.x - z, 2), axis=1)
        #spacecenters = spacecenter(mylabels, spacedata)
        #spacelosses.append(mseloss(spacedata, spacecenters))
        space_err =T.sum(T.pow(spacecenter-spacedata,2),axis=1)
        L1 = self.beta*L + self.lbd*reconst_err + self.spaceweight*space_cost #errors

        cost1 = T.mean(L1)+self.groupweight*group_cost
#        for W in self.W:
#            cost1 += T.sum(W ** 2)  # weight decay

        cost2 = self.lbd*T.mean(reconst_err)#reconst
        cost4 = self.spaceweight*T.mean(space_err)#space
        cost3 = cost1 - cost2-cost4-self.groupweight*group_cost#L
        cost3=self.beta*L#cluster
        cost1=cost1-self.spaceweight*space_cost#test

        # compute the gradients of the cost of the `dA` with respect
        # to its parameters
        gparams_W = T.grad(cost1, self.W)
        gparams_bias = T.grad(cost1, self.bias)
        # generate the list of updates
        updates = []
#        grad_values = []
#        param_norm = []
        # update weights
        for param, delta, gparam in zip(self.W, self.delta_W, gparams_W):
            updates.append((delta, mu*delta - learning_rate * gparam))
            updates.append((param, param + mu*mu*delta -
                            (1+mu)*learning_rate*gparam))
#            grad_values.append(gparam.norm(L=2))
#            param_norm.append(param.norm(L=2))
        # update biases
        for param, delta, gparam in zip(self.bias,
                                        self.delta_bias, gparams_bias):
            updates.append((delta, mu*delta - 2 * learning_rate * gparam))
            updates.append((param, param + mu*mu*delta -
                           (1+mu) * 2 * learning_rate * gparam))
#            grad_values.append(gparam.norm(L=2))
#            param_norm.append(param.norm(L=2))

#        grad_ = T.stack(*grad_values)
#        param_ = T.stack(*param_norm)
        return ((cost1, cost2, cost3,cost4), updates,network_output)

def plot_cost(cost_reconst,cost_cluster,cost_space,cost_group,cost_total,epoch):
    a=range(epoch)
    plt.plot(a, cost_cluster,label='cluster')
    plt.plot(a, cost_reconst,label='reconst')
    plt.plot(a, cost_space,label='space')
    plt.plot(a, cost_group,label='group')
    plt.plot(a, cost_total,label='total')

def init_spaceceter2(idx,spacedata,nclass,n_train_samples):
    count=0
    sum=numpy.zeros(3)
    spacecenters=numpy.zeros((nclass,3))
    for i in range(0,nclass):
        for j in range(0,int(n_train_samples/5)) :
            if idx[j]==i:
                sum=sum+spacedata[j]
                count=count+1
        spacecenters[i]=sum/count
    return spacecenters.astype('float32')

def update_ave_idx(count2,ave_idx,individual_index):
    eta=1/count2
    N=ave_idx.shape[0]
    for i in range(N):
        ave_idx[i]=(1-eta)*ave_idx[i]+eta*individual_index[i]
    count2=count2+1
    return ave_idx,count2
def batch_km2(data, center, count,s,spacecenters,spaceweight,groupweight,ave_index):
    N = data.shape[0]#584
    K = center.shape[0]#2
    tempcenter=numpy.hstack((center,spacecenters*spaceweight))
    km_model = KMeans(n_clusters=K, init=tempcenter,n_init=1)
    tempdata=numpy.hstack((data,s*spaceweight))
    # km_model = KMeans(n_clusters=nClass)
    # check if joint training indeed improve clustering
    idx_ave = km_model.fit_predict(tempdata)
    tempcenter = km_model.cluster_centers_.astype(floatX)
    centers=tempcenter[:,:32]
    spacecenters=tempcenter[:,32:35]

    idx_new = numpy.zeros(N)
    for i in range(N):
        dist = numpy.inf
        ind = 0
        for j in range(K):
            temp_dist = numpy.linalg.norm(tempdata[i] - tempcenter[j])
            if temp_dist < dist:
                dist = temp_dist
                ind = j
        idx_new[i] = ind
    idx = idx_new.astype('int64')
    return idx,centers,count,spacecenters

def batch_km(data, center, count,s,spacecenters,spaceweight,groupweight,ave_index,beta):
    """
    Function to perform a KMeans update on a batch of data, center is the
    centroid from last iteration.

    """
    N = data.shape[0]#584
    K = center.shape[0]#2
    #temp_cost = F.cross_entropy(torch.from_numpy(ave_index), torch.from_numpy(temp_idx))
    #a = torch.from_numpy(ave_index[0:1, :])
    #c = torch.from_numpy(numpy.arange(0,1))
    #temp_cost = F.cross_entropy(a, c)
    # update assignment
    idx = numpy.zeros(N, dtype=numpy.int)
    for i in range(N):
        dist = numpy.inf
        ind = 0
        for j in range(K):
            temp_dist = beta*numpy.linalg.norm(data[i] - center[j])+0*spaceweight*numpy.linalg.norm(s[i]-spacecenters[j])#+groupweight*F.cross_entropy(torch.from_numpy(ave_index[i:i+1,:]),torch.from_numpy(numpy.arange(j,j+1)))
            if temp_dist < dist:
                dist = temp_dist
                ind = j
        idx[i] = ind

    # update centriod
    center_new = center
    spacecenters_new = spacecenters
    for i in range(N):
        c = idx[i]
        count[c] += 1
        eta = 1.0/count[c]
        center_new[c] = (1 - eta) * center_new[c] + eta * data[i]
        spacecenters_new[c] = (1-eta)*spacecenters_new[c]+eta*s[i]
    center_new.astype(numpy.float32)
    spacecenters_new.astype(numpy.float32)


    return idx, center_new, count,spacecenters_new

def manifold_km(manifold_dist,nClass,center_idx):
    N=manifold_dist.shape[0]#584
    idx = numpy.zeros(N, dtype=numpy.int)
    for i in range(N):
        dist = numpy.inf
        ind = 0
        for j in range(K):
            temp_dist = manifold_dist[i,int(center_idx[j])]
            if temp_dist < dist:
                dist = temp_dist
                ind = j
        idx[i] = ind

    dist=numpy.zeros([nClass,N])#6*584
    for i in range(N):
        dist[idx[i]]=dist[idx[i]]+manifold_dist[i]
    center_idx=numpy.zeros(nClass,dtype=numpy.int)
    spacecenters = numpy.zeros((nClass, 3), dtype=numpy.float32)
    for i in range(nClass):
        center_idx[i] = numpy.argmin(dist[i])
    while 1:
        repeated = judgeRepeated(center_idx, nClass)
        if repeated == []:
            break
        else:
            temp = repeated[0]
            dist[temp, int(center_idx[temp])] = numpy.inf
            center_idx[temp] = numpy.argmin(dist[temp])
    for i in range(nClass):
        spacecenters[i] = spacedata[int(center_idx[i])]
    spaceloss=0
    for i in range(nClass):
        spaceloss=spaceloss+dist[i,center_idx[i]]
    return center_idx,spacecenters,idx,spaceloss


def batch_km4(data, center, count,spaceweight,groupweight,ave_index,idx,beta,manifold_dist,spacecount,dist):
    N = data.shape[0]#584
    K = center.shape[0]#2
    nClass=K
    batch_size=manifold_dist.shape[0]
    #temp_cost = F.cross_entropy(torch.from_numpy(ave_index), torch.from_numpy(temp_idx))
    #a = torch.from_numpy(ave_index[0:1, :])
    #c = torch.from_numpy(numpy.arange(0,1))
    #temp_cost = F.cross_entropy(a, c)
    # update assignment
    center_new = center
    #spacecenters_new = spacecenters
    for i in range(N):
        c = idx[i]
        count[c] += 1
        eta = 1.0/count[c]
        center_new[c] = (1 - eta) * center_new[c] + eta * data[i]
        #spacecenters_new[c] = (1-eta)*spacecenters_new[c]+eta*s[i]
    center_new.astype(numpy.float32)
    #spacecenters_new.astype(numpy.float32)
    for i in range(N):
        dist[idx[i]]=(1-1/spacecount[idx[i]])*dist[idx[i]]+(1/spacecount[idx[i]])*manifold_dist[i%batch_size]
        spacecount[idx[i]] = spacecount[idx[i]] + 1
    center_idx=numpy.zeros(nClass)
    spacecenters=numpy.zeros((nClass,3),dtype=numpy.float32)
    dist2=dist.copy()
    for i in range(nClass):
        center_idx[i]=numpy.argmin(dist2[i])
    while 1:
        repeated=judgeRepeated(center_idx,nClass)
        if repeated==[]:
            break
        else:
            temp=repeated[0]
            dist2[temp,int(center_idx[temp])]=numpy.inf
            center_idx[temp]=numpy.argmin(dist2[temp])
    spaceloss = numpy.float32(0)
    for i in range(nClass):
        spacecenters[i]=spacedata[int(center_idx[i])]


    idx = numpy.zeros(N, dtype=numpy.int)
    for i in range(N):
        dist = numpy.inf
        ind = 0
        for j in range(K):
            #x1=beta*numpy.linalg.norm(data[i] - center_new[j])
            #x2=spaceweight*manifold_dist[i,int(center_idx[j])]
            temp_dist = beta*numpy.linalg.norm(data[i] - center_new[j])+\
                        spaceweight*manifold_dist[i%batch_size,int(center_idx[j])]
#                        +groupweight*F.cross_entropy(torch.from_numpy(ave_index[i:i+1,:]),torch.from_numpy(numpy.arange(j,j+1)))
            if temp_dist < dist:
                dist = temp_dist
                ind = j
        spaceloss+=manifold_dist[i%batch_size,int(center_idx[ind])]
        idx[i] = ind
    spaceloss=spaceloss/batch_size

    return idx, center_new, count,spacecenters,center_idx,spaceloss,dist,spacecount

def batch_km3(data, center, count,s,spacecenters,spaceweight,groupweight,ave_index,idx,beta):
    """
    Function to perform a KMeans update on a batch of data, center is the
    centroid from last iteration.

    """
    N = data.shape[0]#584
    K = center.shape[0]#2
    #temp_cost = F.cross_entropy(torch.from_numpy(ave_index), torch.from_numpy(temp_idx))
    #a = torch.from_numpy(ave_index[0:1, :])
    #c = torch.from_numpy(numpy.arange(0,1))
    #temp_cost = F.cross_entropy(a, c)
    # update assignment
    center_new = center
    spacecenters_new = spacecenters
    for i in range(N):
        c = idx[i]
        count[c] += 1
        eta = 1.0/count[c]
        center_new[c] = (1 - eta) * center_new[c] + eta * data[i]
        spacecenters_new[c] = (1-eta)*spacecenters_new[c]+eta*s[i]
    center_new.astype(numpy.float32)
    spacecenters_new.astype(numpy.float32)

    idx = numpy.zeros(N, dtype=numpy.int)
    for i in range(N):
        dist = numpy.inf
        ind = 0
        for j in range(K):
            temp_dist = beta*numpy.linalg.norm(data[i] - center_new[j])+spaceweight*numpy.linalg.norm(s[i]-spacecenters_new[j])#+groupweight*F.cross_entropy(torch.from_numpy(ave_index[i:i+1,:]),torch.from_numpy(numpy.arange(j,j+1)))
            if temp_dist < dist:
                dist = temp_dist
                ind = j
        idx[i] = ind

    # update centriod
    # center_new = center
    # spacecenters_new = spacecenters
    # for i in range(N):
    #     c = idx[i]
    #     count[c] += 1
    #     eta = 1.0/count[c]
    #     center_new[c] = (1 - eta) * center_new[c] + eta * data[i]
    #     spacecenters_new[c] = (1-eta)*spacecenters_new[c]+eta*s[i]
    # center_new.astype(numpy.float32)
    # spacecenters_new.astype(numpy.float32)


    return idx, center_new, count,spacecenters_new

def acc(y_true, y_pred):
    """
    Calculate clustering accuracy. Require scikit-learn installed
    # Arguments
        y: true labels, numpy.array with shape `(n_samples,)`
        y_pred: predicted labels, numpy.array with shape `(n_samples,)`
    # Return
        accuracy, in [0,1]
    """
    y_true = y_true.astype(numpy.int64)
    y_pred = y_pred.astype(numpy.int64)
    y_true = numpy.tile(y_true, int(y_pred.shape[0] / y_true.shape[0]))
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = numpy.zeros((D, D), dtype=numpy.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    # from sklearn.utils.linear_assignment_ import linear_assignment
    ind = linear_sum_assignment(w.max() - w)
    ind = numpy.array(ind).transpose()
    return sum([w[i, j] for i, j in ind]) * 1.0 / y_pred.size, ind

def calculate_sptial_dist(nifti_data,scale='None'):
    # calculate distance as weight
    coords = numpy.where(nifti_data)
    coords = numpy.array(coords).transpose()
    dist = pdist(coords, 'euclidean')
    weight = numpy.zeros([coords.shape[0],coords.shape[0]])
    weight[numpy.diag_indices(coords.shape[0])]=0
    k=0
    for i in range(coords.shape[0]):
        for j in range(i+1,coords.shape[0]):
            weight[i,j] = dist[k]
            k += 1
    weight += weight.transpose()
    if scale is not 'None':
        weight=(weight-weight.min())/(weight.max()-weight.min())*(scale.max()-scale.min())+scale.min()
    return weight

def adjacency(IndCluster):
    num = len(IndCluster)
    adj = numpy.zeros((num,num))
    for i in range(1, num):
        for j in range(i):
            adj[i, j] = IndCluster[i] == IndCluster[j]
    adj = adj + adj.transpose()
    return adj

def get_individual_index(idx,n_train_samples,batch_size,nClass,batch_num):
    temp=numpy.zeros(batch_size,dtype=numpy.int64)

    for i in range(batch_size):
        count=numpy.zeros(nClass)
        for j in range(batch_num):
            count[idx[j*batch_size+i]]=count[idx[j*batch_size+i]]+1
        for k in range(nClass):
            if count[k]==max(count):
                temp[i]=k
    return temp




def SC(data_nii):
    dist = calculate_sptial_dist(data_nii)
    dist_threshould = 3**0.5
    spital_mask = dist <= dist_threshould
    spital_mask[numpy.diag_indices(dist.shape[0])] = 0
    cluster = data_nii[data_nii > 0]
    adj = adjacency(cluster)
    adj = adj * spital_mask  #remove the connectivity between voxels that is nonadjacent in space
    num, com = connected_components(adj,directed='False') # convert adjacency to cluster index
    #the difference of com and cluster is discontinuous voxels
    return com, acc(cluster,com)[0]
def pretrain(sdc,nClass,pretraining_epochs,n_train_batches,diminishing,step_size,finetune_lr,gamma,datasets,batch_size, mu, lr_shared,out_sdc):
    pretrain_fn = sdc.build_pretrain_functions(datasets,batch_size, mu, lr_shared)
    epoch=0
    c=[]
    while (epoch < pretraining_epochs):  # change
        epoch = epoch + 1
        c = []  # total cost
        for minibatch_index in range(int(n_train_batches)):
            # calculate the stepsize
            it = (epoch - 1) * n_train_batches + minibatch_index
            if (it + 1) % step_size == 0 and diminishing is True:
                finetune_lr *= gamma


            # spacebatch.set_value(spacedata[minibatch_index%5*batch_size:
            # (minibatch_index%5 + 1) * batch_size])
            #            lr_shared.set_value( numpy.float32(finetune_lr/numpy.sqrt(epoch)) )
            cost = pretrain_fn(minibatch_index)  #####
            hidden_val = out_sdc(minibatch_index)  # get the hidden value, to update KM
            # Perform mini-batch KM
#            individual_index = numpy.zeros((batch_size, nClass), dtype=numpy.float32)
            c.append(cost)
        #            f.append(cost[3])
        #            g.append(cost[4])

        # check if empty cluster happen, if it does random initialize it
        #        for i in range(nClass):
        #            if count_samples[i] == 0:
        #                rand_idx = numpy.random.randint(low = 0, high = n_train_samples)
        #                # modify the centroid
        #                centers[i] = out_single(rand_idx)

        print('Fine-tuning epoch %d ++++ \n' % (epoch), )
        print('Total cost: %.5f, ' % (numpy.mean(c)) )
        #cost_total.append(numpy.mean(c))
    return c

def judgeRepeated(array,nClass):
    nums={}
    for i in range(nClass):
        if array[i] not in nums:
            nums[array[i]]=i
        else:
            return [nums.get(array[i]),i]
    return []

def init_spacecenter3(idx,nClass,n_train_samples,hidden_array,manifold_dist,batch_size,spacedata):
    dist=numpy.zeros([nClass,batch_size])
    for i in range(n_train_samples):
        dist[idx[i]]=dist[idx[i]]+manifold_dist[i%batch_size]
    center_idx=numpy.zeros(nClass)
    spacecenters=numpy.zeros((nClass,3),dtype=numpy.float32)
    for i in range(nClass):
        center_idx[i]=numpy.argmin(dist[i])
    while 1:
        repeated=judgeRepeated(center_idx,nClass)
        if repeated==[]:
            break
        else:
            temp=repeated[0]
            dist[temp,int(center_idx[temp])]=numpy.inf
            center_idx[temp]=numpy.argmin(dist[temp])
    for i in range(nClass):
        spacecenters[i]=spacedata[int(center_idx[i])]

    count = 0
    sum = numpy.zeros(32)
    centers = numpy.zeros((nClass, 32))
    for i in range(0, nClass):
        for j in range(0, int(n_train_samples / 5)):
            if idx[j] == i:
                sum = sum + hidden_array[j]
                count = count + 1
        centers[i] = sum / count

    return spacecenters.astype('float32'),centers.astype('float32'),center_idx.astype('float32')


def init_spaceceter(idx,spacedata,nclass,n_train_samples,hidden_array):
    count=0
    sum=numpy.zeros(3)
    spacecenters=numpy.zeros((nclass,3))
    for i in range(0,nclass):
        for j in range(0,int(n_train_samples/5)) :
            if idx[j]==i:
                sum=sum+spacedata[j]
                count=count+1
        spacecenters[i]=sum/count

    count = 0
    sum = numpy.zeros(32)
    centers = numpy.zeros((nclass, 32))
    for i in range(0, nclass):
        for j in range(0, int(n_train_samples / 5)):
            if idx[j] == i:
                sum = sum + hidden_array[j]
                count = count + 1
        centers[i] = sum / count
    return spacecenters.astype('float32'),centers.astype('float32')


_inf = float('inf')
_ldist_p = 2#1.1


def riemann_dist(Xi, Xj):
    total = 0.0
    for i in range(len(Xi)):
        if Xi[i]>Xj[i]:
            total += (Xi[i] - Xj[i]) ** 2
        else:
            total += (Xj[i] - Xi[i]) ** 2
    dist = sqrt(total)

    global _ldist_p
    return pow(_ldist_p, dist) - 1

def my_dist2(Xi, Xj):
    total = 0.0
    for i in range(len(Xi)):
        if Xi[i]>Xj[i]:
            total += (Xi[i] - Xj[i]) ** 2
        else:
            total += (Xj[i] - Xi[i]) ** 2
    if total != 1 and total != 2 and total != 3:
        total = 10000

    return sqrt(total)

def euclid_dist(Xi, Xj):
    total = 0.0
    for i in range(len(Xi)):
        if Xi[i]>Xj[i]:
            total += (Xi[i] - Xj[i]) ** 2
        else:
            total+=(Xj[i]-Xi[i])**2
    return sqrt(total)


def matrix(vexlist, dist_func):
    array = []
    size = len(vexlist)
    for i in range(size):
        vexi = vexlist[i]
        array.append([])
        for j in range(size):
            if i == j:
                array[i].append(0)
            else:
                dist = dist_func(vexlist[i], vexlist[j])
                array[i].append(dist)
    return array

def dijkstra2(graph,start,path,cost,max=inf):
    length=len(graph)
    v=[0]*length
    for i in range(length):
        if i == start:
            v[start]=1
        else:
            cost[i]=graph[start][i]
            path[i]=(start if (cost[i]<max) else -1)
    for i in range(1,length):
        minCost=max
        mid_Node = -1
        for check_Node in range(length):
            if v[check_Node]==0 and cost[check_Node]<minCost:
                minCost=cost[check_Node]
                mid_Node=check_Node
        if mid_Node == -1:break
        v[mid_Node]=1
        for NEXT_Node in range(length):
            if v[NEXT_Node]==0 and (graph[mid_Node][NEXT_Node]+cost[mid_Node]<cost[NEXT_Node]):
                cost[NEXT_Node]=graph[mid_Node][NEXT_Node]+cost[mid_Node]
                path[NEXT_Node]=mid_Node
    return cost


def dijkstra(start, end, matrix):
    path = [0]
    size = len(matrix)

    dist = [k for k in matrix[start]]

    while True:
        if len(path) > 1:
            idx = path[-1]
            row = matrix[idx]
            val = dist[idx]

            for i in range(size):
                if i in path:
                    continue
                orig = dist[i]
                caculate = val + row[i]
                if orig > caculate:
                    dist[i] = caculate

        curdist = []
        for i in range(size):
            if i not in path:
                curdist.append(dist[i])

        cur = dist.index(min(curdist))
        path.append(cur)

        if cur == end or len(path) == size - 1:
            break

    return dist[end]


#def manifold_dist(vexlist, start, end):
    #m = matrix(vexlist, riemann_dist)
    #return dijkstra(start, end, m)

def manifold_space():

    return 1


# def homogeneity(idx,batch_size,nClass):
#     data = scio.loadmat("../test/time_m")
#     data1 = data['means_thala']
#
#     class_pcc=numpy.zeros(nClass)
#     count=numpy.zeros(nClass,dtype=numpy.int)
#     time_m=data1.sum(axis=2)
#     time_m=time_m/batch_num
#     for ii in range(nClass):
#             temp=[]
#             for j in range(batch_size):
#                 if idx[j]==ii:
#                     temp.append(time_m[j])
#             count[ii]=len(temp)
#             sum_pcc=0
#             for m in range(count[ii]):
#                 for n in range(count[ii]):
#                     pcc=pearsonr(temp[m],temp[n])
#                     sum_pcc+=pcc[0]
#             class_pcc[ii]=sum_pcc/count[ii]
#     return class_pcc/batch_size,count

# def homogeneity2(idx,batch_size,nClass):
#     data = scio.loadmat("../test/time_m2")
#     data1 = data['means_thala']
#
#     class_pcc = numpy.zeros(nClass)
#     count = numpy.zeros(nClass, dtype=numpy.int)
#     time_m = data1.sum(axis=2)
#     time_m = time_m / batch_num
#     for ii in range(nClass):
#         temp = []
#         for j in range(batch_size):
#             if idx[j] == ii:
#                 temp.append(time_m[j])
#         count[ii] = len(temp)
#         sum_pcc = 0
#         for m in range(count[ii]):
#             for n in range(count[ii]):
#                 pcc = pearsonr(temp[m], temp[n])
#                 sum_pcc += pcc[0]
#         class_pcc[ii] = sum_pcc / count[ii]
#     return class_pcc/batch_size,count

# def homogeneity3(idx,batch_size,nClass):
#     data = scio.loadmat("../jyx/test/time_m3")
#     data1 = data['means_thala']
#
#     class_pcc = numpy.zeros(nClass)
#     count = numpy.zeros(nClass, dtype=numpy.int)
#     time_m = data1.sum(axis=2)
#     time_m = time_m / batch_num
#     for ii in range(nClass):
#         temp = []
#         for j in range(batch_size):
#             if idx[j] == ii:
#                 temp.append(time_m[j])
#         count[ii] = len(temp)
#         sum_pcc = 0
#         for m in range(count[ii]):
#             for n in range(count[ii]):
#                 pcc = pearsonr(temp[m], temp[n])
#                 sum_pcc += pcc[0]
#         class_pcc[ii] = sum_pcc / count[ii]
#     return class_pcc/batch_size,count

def KMtest(FC,nClass,batch_size,batch_num):
    km_model = KMeans(n_clusters=nClass, n_init=10)
    data1 = numpy.reshape(FC, (batch_num,batch_size,400))
    sum_hidden_array = data1.sum(axis=0)
    ave_hidden_array = sum_hidden_array / batch_num
    idx_ave = km_model.fit_predict(ave_hidden_array)
        # centers = km_model.cluster_centers_.astype(floatX)
        # idx_new = numpy.zeros(n_train_samples)
        # for i in range(n_train_samples):
        #     dist = numpy.inf
        #     ind = 0
        #     for j in range(K):
        #         temp_dist = numpy.linalg.norm(FC[i] - centers[j])
        #         if temp_dist < dist:
        #             dist = temp_dist
        #             ind = j
        #     idx_new[i] = ind
        # idx = idx_new.astype('int64')
    return idx_ave
def SCtest(FC,nClass,batch_size,batch_num):
    km_model = SpectralClustering(n_clusters=nClass,n_init=10)
    data1 = numpy.reshape(FC, (batch_num,batch_size,400))
    sum_hidden_array = data1.sum(axis=0)
    ave_hidden_array = sum_hidden_array / batch_num
    idx_ave = km_model.fit_predict(ave_hidden_array)
        # centers = km_model.cluster_centers_.astype(floatX)
        # idx_new = numpy.zeros(n_train_samples)
        # for i in range(n_train_samples):
        #     dist = numpy.inf
        #     ind = 0
        #     for j in range(K):
        #         temp_dist = numpy.linalg.norm(FC[i] - centers[j])
        #         if temp_dist < dist:
        #             dist = temp_dist
        #             ind = j
        #     idx_new[i] = ind
        # idx = idx_new.astype('int64')
    return idx_ave
def ACtest(FC,nClass,batch_size,batch_num):
    km_model = AgglomerativeClustering(n_clusters=nClass)
    data1 = numpy.reshape(FC, (batch_num,batch_size,400))
    sum_hidden_array = data1.sum(axis=0)
    ave_hidden_array = sum_hidden_array / batch_num
    idx_ave = km_model.fit_predict(ave_hidden_array)
        # centers = km_model.cluster_centers_.astype(floatX)
        # idx_new = numpy.zeros(n_train_samples)
        # for i in range(n_train_samples):
        #     dist = numpy.inf
        #     ind = 0
        #     for j in range(K):
        #         temp_dist = numpy.linalg.norm(FC[i] - centers[j])
        #         if temp_dist < dist:
        #             dist = temp_dist
        #             ind = j
        #     idx_new[i] = ind
        # idx = idx_new.astype('int64')
    return idx_ave

def homogeneity4(idx,batch_size,nClass,FC,batch_num):
    data = scio.loadmat("../jyx/test/time_m")
    data1 = numpy.reshape(FC,(batch_num,batch_size,400))

    class_pcc=numpy.zeros(nClass)
    count=numpy.zeros(nClass,dtype=numpy.int)
    time_m=data1.sum(axis=0)
    time_m=time_m/batch_num
    for ii in range(nClass):
            temp=[]
            for j in range(batch_size):
                if idx[j]==ii:
                    temp.append(time_m[j])
            count[ii]=len(temp)
            sum_pcc=0
            for m in range(count[ii]):
                for n in range(count[ii]):
                    pcc=pearsonr(temp[m],temp[n])
                    sum_pcc+=abs(pcc[0])
            class_pcc[ii]=sum_pcc/count[ii]
    return class_pcc/batch_size,count

#def manifold_km()


def test_SdC(Init='', lbd=.01, output_dir='MNIST_results', save_file = '',
             beta=1, spaceweight=1,groupweight=1,finetune_lr=0.005, mu=0.9, pretraining_epochs=50,
             pretrain_lr_base=0.001, training_epochs=150, dataset='toy.pkl.gz',
             batch_size=20, nClass=4, hidden_dim=[100, 50, 2],
             diminishing=True, beta2=1,clusterModel='KM', step_size=20000,
             gamma=0.1, mom_burnin=1000, seed=89677):
    """
    :type Init: string
    :param Init: a string contains the filename of a saved network, the saved network can be loaded to initialize
                 the network. Leave this parameter be an empty string if no saved network available. If failed to
                 find the specified file, the program will initialized the network randomly.

    :type lbd: float
    :param lbd: tuning parameter, multiplied on reconstruction error, i.e. the larger
                lbd the larger weight on minimizing reconstruction error.

    :type output_dir: string
    :param output_dir: the location to save trained network

    :type save_file: string
    :param save_file: the filename to save trained network

    :type beta: float #bias?
    :param beta: the parameter for the clustering term, set to 0 if a pure SAE (without clustering regularization)
                 is intended.

    :type finetune_lr: float
    :param finetune_lr: learning rate used in the finetune stage
    (factor for the stochastic gradient)

    :type mu: float
    :param mu: extrapolation parameter used for implementing Nesterov-type acceleration

    :type pretraining_epochs: int
    :param pretraining_epochs: number of epoch to do pretraining

    :type pretrain_lr: float
    :param pretrain_lr: learning rate to be used during pre-training

    :type training_epochs: int
    :param training_epochs: number of epoch to do optimization

    :type dataset: string
    :param dataset: path of the pickled dataset

    :type batch_size: int
    :param batch_size: number of data samples in one minibatch

    :type nClass: int
    :param nClass: number of clusters

    :hidden dim: array
    :param hidden_dim: the number of neurons in each hidden layer in the forward network, the reconstruction part
                       has a mirror-image structure

    :type diminishing: boolean
    :param diminishing: whether or not to reduce learning rate during optimization, if True, the learning rate is
                        halfed every 5 epochs.
    """
#    inputargs, _ = arguments() # get the input arguments
#block1 Read Data
    #train_set_x,spacedata
    datasets = load_data_shared2(dataset, batch_size,batch_num)
    working_dir = os.getcwd()
    train_set_x, train_set_y = datasets[0]
    FC=train_set_x.get_value()
    datasets_NYU = load_data_shared2("../test/FC_R.mat", 584,25)
    train_set_x_NYU, train_set_y_NYU = datasets_NYU[0]
    FC_NYU = train_set_x_NYU.get_value()

    inDim = train_set_x.get_value().shape[1]
    label_true = numpy.squeeze(numpy.int32(train_set_y.
                                           get_value(borrow=True)))
    index = T.lscalar()
    x = T.matrix('x')

    # compute number of minibatches for training, validation and testing
    n_train_samples = train_set_x.get_value(borrow=True).shape[0]
    n_train_batches = n_train_samples
    n_train_batches /= batch_size

    data = scio.loadmat("../test/993space_R_HCP")
    spacedata = data['space']
    temp2=spacedata[0:10]
#block2 manifold space
    m = matrix(spacedata[0:batch_size], my_dist2)
    # mm=matrix(spacedata[0:batch_size],euclid_dist)
    # m1=numpy.asarray(m)
    print('1')
    manifold_dist=numpy.zeros([batch_size,batch_size])
    manifold_dist2 = numpy.zeros([batch_size, batch_size])
    path=[0]*batch_size
    cost=[0]*batch_size
    manifold_dist=numpy.load("../manifold_dist2_R_HCP.npy")

    # for i in range(batch_size):
    #     path = [0] * batch_size
    #     cost = [0] * batch_size
    #     path1 = [0] * batch_size
    #     cost1 = [0] * batch_size
    #     manifold_dist[i]=dijkstra2(m,i,path,cost,inf)
    #     #manifold_dist2[i]=dijkstra2(mm,i,path1,cost1,inf)
    #     print('%d'%i)
    # #numpy.save("../manifold_dist", manifold_dist)
    # numpy.save("../manifold_dist2_R_HCP", manifold_dist)


     #numpy random generator
    # start-snippet-3
#    numpy_rng = numpy.random.RandomState(89677)
#    print 'The random seed is: %d' % seed
    numpy_rng = numpy.random.RandomState(89677)
    print('The random seed is: %d' % seed)
    try:
        os.chdir(output_dir)
    except OSError:
        os.mkdir(output_dir)
        os.chdir(output_dir)
#"../test/DCN-New-master/hijklmn.py"
    # construct the stacked denoising autoencoder class
#block3 instnetwork
    def instNetwork():
        """
        Instantiate the network

        kwargs contains all the input arguments of test_SdC
        """
        if clusterModel == 'KM':
            className = SdC_KM
        #elif clusterModel == 'EMC':
            #className = SdC_EMC
        #elif clusterModel == 'MMC':
            #className = SdC_MMC
        else:
            raise ValueError('Undefined cluster model!')

        if Init == '':#
            sdc = className(
                numpy_rng=numpy_rng,
                n_ins=inDim,
                lbd=lbd,
                beta=beta,
                spaceweight=spaceweight,
                groupweight=groupweight,
                input=x,
                hidden_layers_sizes=hidden_dim
            )
        else:
            try:
                en_para=[]
                de_para=[]
                saved_params=[None]*12
                for i in range(1, 5):
                    premodel = torch.load('../test/DAE/ckpt/Lay'+str(i)+'FC_Rpretrain_ae.pkl')
                    p1, p2 = extract_para(premodel)
                    saved_params[i-1]=p1[0].T.cpu().numpy()
                    saved_params[2*i+2]=p1[1].cpu().numpy()
                    saved_params[2*i+3]=p2[1].cpu().numpy()
                #with gzip.open(Init, 'rb') as f:
                    #saved_params = cPickle.load(f,encoding='iso-8859-1')['network']
                #saved_params[0]=saved_params[0][:400]
                #saved_params[5]=saved_params[5][:400]
                sdc = className(
                        numpy_rng=numpy_rng,
                        n_ins=inDim,
                        lbd=lbd,
                        beta=beta,
                        spaceweight=spaceweight,
                        groupweight=groupweight,
                        input=x,
                        hidden_layers_sizes=hidden_dim,
                        Param_init=saved_params
                    )
                print('... loading saved network succeeded')
            except IOError:
                print ('Cannot find the saved network,' +
                                      'using random initializations.',file=sys.stderr)
                sdc = className(
                        numpy_rng=numpy_rng,
                        n_ins=inDim,
                        lbd=lbd,
                        beta=beta,
                        spaceweight=spaceweight,
                        groupweight=groupweight,
                        input=x,
                        hidden_layers_sizes=hidden_dim
                    )
        return sdc
    sdc = instNetwork()
    #########################
    # PRETRAINING THE MODEL #
    #########################
    if pretraining_epochs == 0 or Init != '':
        print('... skipping pretraining')
    else:
        print('... getting the pretraining functions')
        pretraining_fns = sdc.pretraining_functions(train_set_x=train_set_x,
                                                    batch_size=batch_size)

        print('... pre-training the model')
        start_time = timeit.default_timer()
        # Pre-train layer-wise
        corruption_levels = 0*numpy.ones(len(hidden_dim), dtype=numpy.float32)

        pretrain_lr_shared = theano.shared(numpy.asarray(pretrain_lr_base,
                                                         dtype=floatX),
                                           borrow=True)
        mu_shared = theano.shared(numpy.asarray(mu, dtype=floatX), borrow=True)
        for i in range(sdc.n_layers):
            # go through pretraining epochs
            pretrain_lr = pretrain_lr_base
            for epoch in range(pretraining_epochs):
                # go through the training set
                c = []
                for batch_index in range(int(n_train_batches)):
                    it = (epoch) * n_train_batches + batch_index
                    if (it+1) % step_size == 0:
                        pretrain_lr *= gamma
                    if it < mom_burnin:
                        mu_shared.set_value(numpy.float32(0))
                    else:
                        mu_shared.set_value(numpy.float32(mu))
                    pretrain_lr_shared.set_value(numpy.float32(pretrain_lr))
                    cost = pretraining_fns[i](index=batch_index,
                                              corruption=corruption_levels[i],
                                              lr=pretrain_lr_shared.get_value(),
                                              mu=mu_shared.get_value())
                    c.append(cost)

                print('Pre-training layer %i, epoch %d, cost ' % (i, epoch),)
                print(numpy.mean(c))

        end_time = timeit.default_timer()
        print ('The pretraining code for file ' +
                              os.path.split(__file__)[1] +
                              ' ran for %.2fm' %
                              ((end_time - start_time) / 60.),file=sys.stderr)
        network = [param.get_value() for param in sdc.W] + \
                  [param.get_value() for param in sdc.bias]
        package = {'network': network}
        with gzip.open('deepclus_' + str(nClass) + '_pretrain.pkl.gz', 'wb') \
                as f:
            cPickle.dump(package, f, -1)

    ########################
    # FINETUNING THE MODEL #
    ########################



#block4 init_clusters
    def init_cluster3(data):
        km_model = KMeans(n_clusters=nClass, n_init=100)
        data1 = numpy.reshape(data, (hidden_size[0], hidden_size[1], hidden_size[2]))
        sum_hidden_array = data1.sum(axis=0)
        ave_hidden_array = sum_hidden_array / n_train_batches
        # km_model = KMeans(n_clusters=nClass)
        # check if joint training indeed improve clustering
        idx_ave = km_model.fit_predict(ave_hidden_array)
        centers = km_model.cluster_centers_.astype(floatX)

        idx_new = numpy.zeros(n_train_samples)
        for i in range(n_train_samples):
            dist = numpy.inf
            ind = 0
            for j in range(K):
                temp_dist = numpy.linalg.norm(data[i] - centers[j])
                if temp_dist < dist:
                    dist = temp_dist
                    ind = j
            idx_new[i] = ind
        idx = idx_new.astype('int64')
        return idx

    def init_cluster2(data):
        if clusterModel == 'KM':
            km = KMeans(n_clusters=nClass, n_init=100)
            km.fit(data[0:batch_size])
            idx=numpy.zeros(n_train_samples)
            idx0=km.labels_
            idx0=idx0.astype(numpy.int64)
            idx[0:batch_size]=idx0
            D=max(idx0)+1
            w = numpy.zeros((D, D), dtype=numpy.int64)
            for i in range(1,int(n_train_batches)):
                km.fit(data[i*batch_size:(i+1)*batch_size])
                idx1=km.labels_
                idx1=idx1.astype(numpy.int64)
                for k in range(idx0.size):
                    w[idx1[k], idx0[k]] = w[idx1[k], idx0[k]] + 1
                ind=linear_sum_assignment(w.max()-w)
                ind = numpy.array(ind).transpose()
                for j in range(batch_size):
                    idx[i * batch_size + j] = ind[idx1[j],1]
        idx = idx.astype(numpy.int32)
        return idx
    def init_cluster(data):
        if clusterModel == 'KM':
            km = KMeans(n_clusters=nClass, n_init=100)
            km.fit(data)
            idx = km.labels_
            centers = km.cluster_centers_
        elif clusterModel == 'EMC':
            # use random data point to initialize
            randIdx = numpy.random.randint(0, data[0])
            idx = numpy.zeros(data[0])
            centers = data[randIdx]
            for i in range(data[0]):
                innerProd = centers.dot(data[i].T)
                idx[i] = numpy.argmin(innerProd)
        elif clusterModel == 'MMC':
            pass
        else:
            pass

        centers = centers.astype(numpy.float32)
        idx = idx.astype(numpy.int32)
        return idx, centers

    out = sdc.get_output()
    out_sdc = theano.function(
        [index],
        outputs=out,
        givens={x: train_set_x[index * batch_size:
                               (index + 1) * batch_size]}
    )###

    center = theano.shared(numpy.zeros((nClass,32),
                                              dtype=numpy.float32),
                                  borrow=True)
    reconst = sdc.get_center_reconst(center)
    out_center=theano.function(
        [],
        outputs=reconst,
        givens={x:center}
    )
#block5 pretrain
    lr_shared = theano.shared(numpy.asarray(finetune_lr,
                                            dtype='float32'),
                              borrow=True)
    c = pretrain(sdc, nClass, pretraining_epochs, n_train_batches, diminishing, step_size, pretrain_lr_base, gamma,
                 datasets, batch_size, mu, lr_shared, out_sdc)
    hidden_val = []
    for batch_index in range(int(n_train_batches)):
        hidden_val.append(out_sdc(batch_index))

    hidden_array = numpy.asarray(hidden_val)
    hidden_size = hidden_array.shape
    hidden_array = numpy.reshape(hidden_array,
                                 (hidden_size[0] * hidden_size[1],
                                  hidden_size[2]))
    with gzip.open('hidden_init.pkl.gz', 'wb') as f:
        cPickle.dump((hidden_array, label_true), f, protocol=0)
#    hidden_array  = normalize(hidden_array, norm='l2', axis=1)

    data = scio.loadmat("../test/993space_R_HCP")
    spacedata = data['space']

    #idx, centers = init_cluster(hidden_array)
    #idx, centers = init_cluster(hidden_array)
    idx = init_cluster3(hidden_array)
    spacecenters, centers,center_idx = init_spacecenter3(idx, nClass, n_train_samples, hidden_array,manifold_dist,
                                              batch_size,spacedata)
    for i in range(100):
         center_idx,spacecenters,idx_mani,spaceloss=manifold_km(manifold_dist, nClass, center_idx)
         print('spaceloss=%f'%spaceloss)
    result = numpy.zeros((91,109,91))
    for i in range(batch_size):
        result[spacedata[i, 0], spacedata[i, 1], spacedata[i, 2]] = idx_mani[i] + 1
    scio.savemat("../manifoldresult2_HCP.mat", {'result': result})
    #spacecenters2,centers2=init_spaceceter(idx, spacedata, nClass, n_train_samples, hidden_array)
    #idx,centers= init_cluster(train_set_x.get_value())
    #spacecenters = init_spaceceter2(idx,spacedata,nClass,n_train_samples)
    ave_index=numpy.zeros((batch_size,nClass),dtype=numpy.float32)
    for i in range(n_train_samples):
        ave_index[i%batch_size,idx[i]]=ave_index[i%batch_size,idx[i]]+1
    ave_index=ave_index/n_train_batches

    # hidden_zero = numpy.zeros_like(hidden_array)
    # zeros_count = numpy.sum(numpy.equal(hidden_array, hidden_zero), axis = 0)

    center_shared = theano.shared(numpy.zeros((batch_size, hidden_dim[-1]),
                                              dtype=numpy.float32),
                                  borrow=True)
    spacecenter_shared = theano.shared(numpy.zeros((batch_size,3),
                                                   dtype=numpy.float32),
                                       borrow=True)
    spacebatch = theano.shared(numpy.zeros((batch_size,3),
                                           dtype=numpy.float32),
                               borrow=True)
    spacebatch.set_value(spacedata[0: batch_size])
    nmi = 1
    #print ( 'Initial NMI for deep clustering: %.2f' % (nmi),file=sys.stderr)

    ari = 1
    #print ('ARI for deep clustering: %.2f' % (ari),file=sys.stderr)

    #try:
        #ac = acc(idx, label_true)
    #except AssertionError:
        #ac = 0
        #print('Number of predicted cluster mismatch with ground truth.')

    #print ('ACC for deep clustering: %.2f' % (ac),file=sys.stderr)
    lr_shared = theano.shared(numpy.asarray(finetune_lr,
                                            dtype='float32'),
                              borrow=True)

    print('... getting the finetuning functions')
    group_cost=theano.shared(numpy.float32(0),borrow=True)
    space_cost=theano.shared(numpy.float32(0),borrow=True)
    train_fn = sdc.build_finetune_functions(datasets,center_shared,batch_size,mu,lr_shared,spacecenter_shared,spacebatch,group_cost,space_cost)

    #train_fn = sdc.build_finetune_functions(
        #datasets=datasets,
        #centers=center_shared,
        #batch_size=batch_size,
        #mu=mu,
        #learning_rate=lr_shared,
    #)
#block6 train
    print('... finetunning the model')

    start_time = timeit.default_timer()
    done_looping = False
    epoch = 0

    res_metrics = numpy.zeros((int(training_epochs/5 + 1), 3), dtype=numpy.float32)
#    res_metrics[0] = numpy.array([nmi, ari, ac])
    group_cost.set_value(0)
    space_cost.set_value(0)
    count = 1000*numpy.ones(nClass, dtype=numpy.int)
    count2= batch_num
    cost_reconst = []
    cost_cluster = []
    cost_space = []
    cost_group = []
    cost_total = []
    testidx=[]
    count = numpy.ones(nClass, dtype=numpy.int)
    spacecount = numpy.ones(nClass, dtype=numpy.int)
    while (epoch < training_epochs) and (not done_looping) :#and(epoch<3 or cost_total[-1]<cost_total[-2] or cost_total[-2]<cost_total[-3]):#change
        epoch = epoch + 1
        c = []  # total cost
        d = []  # cost of reconstruction
        e = []  # cost of clustering
        f = []  # learning_rate
        g = []
        h = []
        j=[]
        # count the number of assigned  data sample
        # perform random initialization of centroid if empty cluster happens
        count_samples = numpy.zeros((nClass))
        count_idx = numpy.zeros(nClass)
        for m in range(batch_size*batch_num):
            count_idx[idx[m]] = count_idx[idx[m]] + 1
        print('a')
        for minibatch_index in range(int(n_train_batches)):
            # calculate the stepsize
            it = (epoch - 1) * n_train_batches + minibatch_index
            if (it+1) % step_size == 0 and diminishing is True:
                finetune_lr *= gamma

            lr_shared.set_value( numpy.float32(finetune_lr))
            center_shared.set_value(centers[idx[minibatch_index * batch_size:
                                    (minibatch_index + 1) * batch_size]])
            spacecenter_shared.set_value(spacecenters[idx[minibatch_index*batch_size:
                                    (minibatch_index + 1) * batch_size]])
            #spacebatch.set_value(spacedata[minibatch_index%5*batch_size:
                                           #(minibatch_index%5 + 1) * batch_size])
#            lr_shared.set_value( numpy.float32(finetune_lr/numpy.sqrt(epoch)) )
#subblock1 network
            cost = train_fn(minibatch_index)#####
            hidden_val = out_sdc(minibatch_index)# get the hidden value, to update KM
            s=spacedata[minibatch_index%5*batch_size:
                        (minibatch_index%5+1)*batch_size]
            # Perform mini-batch KM
         #   temp_idx, centers, count,spacecenters = batch_km2(hidden_val, centers, count,s,spacecenters,spaceweight,groupweight,ave_index)
           # temp_idx, centers, count, spacecenters = batch_km(hidden_val, centers, count, s, spacecenters, spaceweight,groupweight, ave_index,beta)

            dist2=numpy.zeros([nClass,batch_size])
#subblock2 kmeans
            temp_idx, centers, count, spacecenters,center_idx,spaceloss ,dist,spacecount= batch_km4(hidden_val, centers, count,
                                                               spaceweight,groupweight, ave_index,idx,beta,
                                                               manifold_dist,spacecount,dist2)
#            for i in range(nClass):
            individual_index=numpy.zeros((batch_size,nClass),dtype=numpy.float32)
            for i in range(batch_size):
                individual_index[i , temp_idx[i]] = individual_index[i , temp_idx[i]] + 1
                #count_samples[i] += temp_idx.shape[0] - numpy.count_nonzero(temp_idx - i)
            ave_index,count2=update_ave_idx(count2,ave_index,individual_index)
#            center_shared.set_value(numpy.float32(temp_center))
            temp_cost=F.cross_entropy(torch.from_numpy(ave_index), torch.from_numpy(temp_idx))
            group_cost.set_value(0*temp_cost.numpy())
            space_cost.set_value(numpy.float32(spaceloss))
            idx[minibatch_index * batch_size:(minibatch_index + 1) * batch_size] = temp_idx
            temploss=0
            for i in range (batch_size):
                temploss=temploss+manifold_dist[i,int(center_idx[temp_idx[i]])]
            # testidx.append(temp_idx)
            # testidx2=numpy.asarray(testidx)
            c.append(cost[0])
            d.append(cost[1])
            e.append(cost[2])
            h.append(spaceweight*spaceloss)
            j.append(group_cost.get_value())

#            f.append(cost[3])
#            g.append(cost[4])

        # check if empty cluster happen, if it does random initialize it
#        for i in range(nClass):
#            if count_samples[i] == 0:
#                rand_idx = numpy.random.randint(low = 0, high = n_train_samples)
#                # modify the centroid
#                centers[i] = out_single(rand_idx)
        testidx.append(idx[:batch_size])
        testidx2=numpy.asarray(testidx)
        print('Fine-tuning epoch %d ++++ \n' % (epoch),)
        print ('Total cost: %.5f, ' % (numpy.mean(c)) +
               'Reconstruction: %.5f, ' % (numpy.mean(d)) +
               'Clustering: %.5f, ' % (numpy.mean(e))+
               'Space: %.5f, ' % (numpy.mean(h))+
               'group: %.5f, '%(numpy.mean(j)))

        cost_reconst.append(numpy.mean(d))
        cost_cluster.append(numpy.mean(e))
        cost_space.append(numpy.mean(h))
        cost_group.append(numpy.mean(j))
        cost_total.append(numpy.mean(c))

#        print 'Learning rate: %.6f' %numpy.mean(f)
#subblock3
        # half the learning rate every 5 epochs
        if epoch % 10 == 0:
            #if diminishing is True:
                #finetune_lr /= 5
#            nmi = metrics.normalized_mutual_info_score(label_true, idx)
            # print >> sys.stderr, ('NMI before KMeans: %.2f' % nmi)

            hidden_val = []
            for batch_index in range(int(n_train_batches)):#25
                hidden_val.append(out_sdc(batch_index))
            hidden_array = numpy.asarray(hidden_val)
            hidden_size = hidden_array.shape
            sum_hidden_array=hidden_array.sum(axis=0)
            ave_hidden_array=sum_hidden_array/n_train_batches
            hidden_array = numpy.reshape(hidden_array,
                                        (hidden_size[0] *
                                          hidden_size[1], hidden_size[2]))

            count=numpy.ones(nClass,dtype=numpy.int)
            spacecount=numpy.ones(nClass,dtype=numpy.int)
            temp_idx, centers, count, spacecenters, \
            center_idx, spaceloss, dist, spacecount = batch_km4(hidden_array,centers, count, spaceweight,
                                                                groupweight,ave_index, idx,beta,
                                                                manifold_dist,spacecount,dist2)


            idx = temp_idx.astype('int64')
            ave_index=numpy.zeros((batch_size,nClass),dtype=numpy.float32)
            for i in range(n_train_samples):
               ave_index[i % batch_size, idx[i]] = ave_index[i % batch_size, idx[i]] + 1
            ave_index = ave_index / n_train_batches

         #evaluate the clustering performance every 5 epoches
        #if epoch % 5 == 0:
            #nmi = metrics.normalized_mutual_info_score(label_true, idx)
            #ari = metrics.adjusted_rand_score(label_true, idx)
            #try:
                #ac = acc(idx, label_true)
            #except AssertionError:
                #ac = 0
                #print('Number of predicted cluster' +
                      #'mismatch with ground truth.')
            #res_metrics[int(epoch/5)] = numpy.array([nmi, ari, ac])
#block7 result
    # get the hidden values, to make a plot
    hidden_val = []
    for batch_index in range(int(n_train_batches)):  # 25
        hidden_val.append(out_sdc(batch_index))
    hidden_array = numpy.asarray(hidden_val)
    hidden_size = hidden_array.shape
    sum_hidden_array = hidden_array.sum(axis=0)
    ave_hidden_array = sum_hidden_array / n_train_batches
    km_model = KMeans(n_clusters=nClass, n_init=100)#init=centers)
    # km_model = KMeans(n_clusters=nClass)
    # check if joint training indeed improve clustering
    idx_ave = km_model.fit_predict(ave_hidden_array)
    centers = km_model.cluster_centers_.astype(floatX)
    hidden_array = numpy.reshape(hidden_array,
                                 (hidden_size[0] *
                                  hidden_size[1], hidden_size[2]))
    idx_new = numpy.zeros(n_train_samples)
    for i in range(n_train_samples):
        dist = numpy.inf
        ind = 0
        for j in range(K):
            temp_dist = beta2*numpy.linalg.norm(hidden_array[i] - centers[j])   + spaceweight * manifold_dist[i%batch_size,int(center_idx[j])] #+ 0.5 * groupweight * F.cross_entropy(torch.from_numpy(ave_index[i:i + 1, :]),torch.from_numpy(numpy.arange(j, j + 1)))
            if temp_dist < dist:
                dist = temp_dist
                ind = j
        idx_new[i] = ind
    idx_new=idx_new.astype('int64')
    #class_pcc = homogeneity(idx, batch_size, nClass)
    ave_idx1 = get_individual_index(idx_new, n_train_samples, batch_size, nClass,batch_num)
    result = numpy.zeros((91,109,91))
    for i in range(batch_size):
        result[spacedata[i, 0], spacedata[i, 1], spacedata[i, 2]] = ave_idx1[i] + 1
    #scio.savemat("../testresult2_8_1.mat", {'result': result})


    #hidden_val = []
    idx = []
    for batch_index in range(int(n_train_batches)):
        batch_val = out_sdc(batch_index)
        batch_idx = numpy.zeros(batch_size, dtype=numpy.int)
        for i in range(batch_size):
            dist = numpy.inf
            ind = 0
            for j in range(K):
                xx = beta2*numpy.linalg.norm(batch_val[i] - centers[j])
                xxx = spaceweight * manifold_dist[i % batch_size, int(center_idx[j])]
                temp_dist = beta2*numpy.linalg.norm(batch_val[i] - centers[j]) + spaceweight * manifold_dist[
                    i % batch_size, int(center_idx[
                                            j])]  # + 0.5*groupweight*F.cross_entropy(torch.from_numpy(ave_index[i:i + 1, :]),torch.from_numpy(numpy.arange(j, j + 1)))
                if temp_dist < dist:
                    dist = temp_dist
                    ind = j
            batch_idx[i] = ind
        idx.append(batch_idx)
    idx_array = numpy.asarray(idx)
    idx_size = idx_array.shape
    idx_array = numpy.reshape(idx_array,
                              (idx_size[0] * idx_size[1]))
    class_pcc,count1 = homogeneity4(idx_array, batch_size, nClass,FC,batch_num)

    ave_idx1 = get_individual_index(idx_array, n_train_samples, batch_size, nClass,batch_num)
    result = numpy.zeros((91,109,91))
    for i in range(batch_size):
        result[spacedata[i, 0], spacedata[i, 1], spacedata[i, 2]] = ave_idx1[i] + 1

    dataset = "../test/FCtest1_R_HCP.mat"
    datasets2 = load_data_shared3(dataset, batch_size,test_num)
    train_set_x2, train_set_y2 = datasets2[0]
    FC2=train_set_x2.get_value()
    out_sdc2 = theano.function(
        [index],
        outputs=out,
        givens={x: train_set_x2[index * batch_size:
                               (index + 1) * batch_size]}
    )  ###

    hidden_val2 = []
    for batch_index in range(int(test_num)):  # 25
        hidden_val2.append(out_sdc2(batch_index))
    hidden_array2 = numpy.asarray(hidden_val2,dtype=object)
    hidden_size = hidden_array2.shape
    sum_hidden_array = hidden_array2.sum(axis=0)
    ave_hidden_array = sum_hidden_array / test_num
    km_model = KMeans(n_clusters=nClass, n_init=100)  # init=centers)
    # km_model = KMeans(n_clusters=nClass)
    # check if joint training indeed improve clustering
    idx_ave = km_model.fit_predict(ave_hidden_array)
    centers = km_model.cluster_centers_.astype(floatX)

    idx = []
    for batch_index in range(int(test_num)):
        batch_val2 = out_sdc2(batch_index)
        batch_idx = numpy.zeros(batch_size, dtype=numpy.int)
        for i in range(batch_size):
            dist = numpy.inf
            ind = 0
            for j in range(K):
                xx = beta2 * numpy.linalg.norm(batch_val2[i] - centers[j])
                xxx = spaceweight * manifold_dist[i % batch_size, int(center_idx[j])]
                temp_dist = beta2*numpy.linalg.norm(batch_val2[i] - centers[j]) + spaceweight * manifold_dist[
                    i % batch_size, int(center_idx[
                                            j])]  # + 0.5*groupweight*F.cross_entropy(torch.from_numpy(ave_index[i:i + 1, :]),torch.from_numpy(numpy.arange(j, j + 1)))
                if temp_dist < dist:
                    dist = temp_dist
                    ind = j
            batch_idx[i] = ind
        idx.append(batch_idx)
    idx_array2 = numpy.asarray(idx)
    idx_size2 = idx_array2.shape
    idx_array2 = numpy.reshape(idx_array2,
                               (idx_size2[0] * idx_size2[1]))
    ave_idx2 = get_individual_index(idx_array2, n_train_samples, batch_size, nClass, test_num)
    result = numpy.zeros((91, 109, 91))
    for i in range(batch_size):
        result[spacedata[i, 0], spacedata[i, 1], spacedata[i, 2]] = ave_idx2[i] + 1
    scio.savemat("../ClusterResult2_"+str(nClass)+"_R_HCP.mat", {'result': result})
    scio.savemat("../idx_"+str(nClass)+"_R_HCP.mat", {'idx': idx_array2})

    idx=[]
    for batch_index in range(int(test_num)):
        ave_val=out_sdc2(0)
        for m in range(1,int(test_num)):
            ave_val=ave_val+out_sdc2(m)
        ave_val=(ave_val-out_sdc2(batch_index))/(test_num-1)

        batch_idx = numpy.zeros(batch_size, dtype=numpy.int)
        for i in range(batch_size):
            dist = numpy.inf
            ind = 0
            for j in range(K):
                temp_dist = beta2*numpy.linalg.norm(ave_val[i] - centers[j]) +spaceweight* manifold_dist[i%batch_size,int(center_idx[j])] #+ 0.5*groupweight*F.cross_entropy(torch.from_numpy(ave_index[i:i + 1, :]),torch.from_numpy(numpy.arange(j, j + 1)))
                if temp_dist < dist:
                    dist = temp_dist
                    ind = j
            batch_idx[i] = ind
        idx.append(batch_idx)
    ave_array2=numpy.asarray(idx)
    idx_size2=ave_array2.shape
    ave_array2=numpy.reshape(ave_array2,
                                (idx_size2[0]*idx_size2[1]))


    #class_pcc2,count2 = homogeneity4(idx_array2, batch_size, nClass,FC2,test_num)
    ave_acc = numpy.zeros(int(test_num))
    for n in range(int(test_num)):
        ave_acc[n] = acc(ave_array2[n * batch_size:(n + 1) * batch_size],
                         idx_array2[n * batch_size:(n + 1) * batch_size])[0]


    dataset = "../test/FCtest2_R_HCP.mat"
    datasets3 = load_data_shared3(dataset, batch_size,test_num)
    train_set_x3, train_set_y3 = datasets3[0]
    FC3=train_set_x3.get_value()
    out_sdc3 = theano.function(
        [index],
        outputs=out,
        givens={x: train_set_x3[index * batch_size:
                               (index + 1) * batch_size]}
    )  ###
    hidden_val = []
    for batch_index in range(int(test_num)):  # 25
        hidden_val.append(out_sdc3(batch_index))
    hidden_array = numpy.asarray(hidden_val)
    hidden_size = hidden_array.shape
    sum_hidden_array = hidden_array.sum(axis=0)
    ave_hidden_array = sum_hidden_array / test_num
    km_model = KMeans(n_clusters=nClass, n_init=100)  # init=centers)
    # km_model = KMeans(n_clusters=nClass)
    # check if joint training indeed improve clustering
    idx_ave = km_model.fit_predict(ave_hidden_array)
    centers = km_model.cluster_centers_.astype(floatX)
    idx = []
    for batch_index in range(int(test_num)):
        batch_val3 = out_sdc3(batch_index)
        batch_idx = numpy.zeros(batch_size, dtype=numpy.int)
        for i in range(batch_size):
            dist = numpy.inf
            ind = 0
            for j in range(K):
                temp_dist = beta2*numpy.linalg.norm(batch_val3[i] - centers[j]) + spaceweight * manifold_dist[i%batch_size,int(center_idx[j])] #+ 0.5*groupweight*F.cross_entropy(torch.from_numpy(ave_index[i:i + 1, :]),torch.from_numpy(numpy.arange(j, j + 1)))
                if temp_dist < dist:
                    dist = temp_dist
                    ind = j
            batch_idx[i] = ind
        idx.append(batch_idx)
    idx_array3 = numpy.asarray(idx)
    idx_size3 = idx_array3.shape
    idx_array3 = numpy.reshape(idx_array3,
                               (idx_size3[0] * idx_size3[1]))
    #class_pcc3,count3 = homogeneity4(idx_array3, batch_size, nClass,FC3,test_num)
    ave_idx1 = get_individual_index(idx_array, n_train_samples, batch_size, nClass,batch_num)
    ave_idx2 = get_individual_index(idx_array2, n_train_samples, batch_size, nClass,test_num)
    ave_idx3 = get_individual_index(idx_array3, n_train_samples, batch_size, nClass,test_num)



    result = numpy.zeros((91,109,91))
    result2 = numpy.zeros((91,109,91))
    result3 = numpy.zeros((91,109,91))
    for i in range(batch_size):
        result[spacedata[i, 0], spacedata[i, 1], spacedata[i, 2]] = ave_idx1[i] + 1
        result2[spacedata[i, 0], spacedata[i, 1], spacedata[i, 2]] = ave_idx2[i] + 1
        result3[spacedata[i, 0], spacedata[i, 1], spacedata[i, 2]] = ave_idx3[i] + 1

    #scio.savemat("../result_L_6c.mat", {'result': result})
    #scio.savemat("../result2_L_6c.mat", {'result2': result2})
    #scio.savemat("../result3_L_6c.mat", {'result3': result3})



    center.set_value(centers)
    center_out = out_center()
    #scio.savemat("../center_6_400_L.mat", {'center': center_out})

    scio.savemat("../center_"+str(nClass)+"_R_HCP.mat", {'center': center_out})
    # scio.savemat("../center2_6_400.mat", {'center2': center_out2})
    # scio.savemat("../center3_6_400.mat", {'center3': center_out3})
    contrast_homo=scio.loadmat("../homo_"+str(nClass)+"_R_contrast.mat")
    contrast_homo= contrast_homo['output_homogeneity']
    FC1 = datasets[0][0].get_value()
    FC2 = datasets2[0][0].get_value()
    FC3 = datasets3[0][0].get_value()
    # idx_km=KMtest(FC1,nClass,batch_size)
    idx_km2 = KMtest(FC2, nClass, batch_size,test_num)
    idx_km3 = KMtest(FC3, nClass, batch_size,test_num)
    # idx_SC=SCtest(FC1,nClass,batch_size)
    # idx_SC2 = SCtest(FC2, nClass, batch_size)
    # idx_SC3 = SCtest(FC3, nClass, batch_size)
    # idx_AC=ACtest(FC1,nClass,batch_size)
    # idx_AC2 = ACtest(FC2, nClass, batch_size)
    # idx_AC3 = ACtest(FC3, nClass, batch_size)
    # class_pcc_kmeans1,count_km1 = homogeneity4(idx_km, batch_size, nClass,FC)
    class_pcc2, count2 = homogeneity4(ave_idx2, batch_size, nClass, FC2, test_num)
    class_pcc3, count3 = homogeneity4(ave_idx3, batch_size, nClass, FC3, test_num)
    class_pcc_kmeans2,count_km2 = homogeneity4(idx_km2, batch_size, nClass,FC2,test_num)
    class_pcc_kmeans3,count_km3 = homogeneity4(idx_km3, batch_size, nClass,FC3,test_num)
    # class_pcc_SC1,count_SC1 = homogeneity4(idx_SC, batch_size, nClass,FC)
    # class_pcc_SC2,count_SC2 = homogeneity4(idx_SC2, batch_size, nClass,FC2)
    # class_pcc_SC3,count_SC3 = homogeneity4(idx_SC3, batch_size, nClass,FC3)
    # class_pcc_AC1,count_AC1 = homogeneity4(idx_AC, batch_size, nClass,FC)
    # class_pcc_AC2,count_AC2 = homogeneity4(idx_AC2, batch_size, nClass,FC2)
    # class_pcc_AC3,count_AC3 = homogeneity4(idx_AC3, batch_size, nClass,FC3)
    class_pcc_mani1,count_mani1=homogeneity4(idx_mani,batch_size,nClass,FC,batch_num)
    class_pcc_mani2, count_mani2 = homogeneity4(idx_mani, batch_size, nClass,FC2,test_num)
    class_pcc_mani3, count_mani3 = homogeneity4(idx_mani, batch_size, nClass,FC3,test_num)
    output_homogeneity = numpy.zeros((3, 5))
    output_homogeneity[0,0] = numpy.sum(class_pcc)
    output_homogeneity[1,0] = numpy.sum(class_pcc2)
    output_homogeneity[2,0] = numpy.sum(class_pcc3)
    # output_homogeneity[0,1] = numpy.sum(class_pcc_kmeans1)
    #output_homogeneity[1,1] = numpy.sum(class_pcc_kmeans2)
    #output_homogeneity[2,1] = numpy.sum(class_pcc_kmeans3)
    # output_homogeneity[0,2] = numpy.sum(class_pcc_SC1)
    # output_homogeneity[1,2] = numpy.sum(class_pcc_SC2)
    # output_homogeneity[2,2] = numpy.sum(class_pcc_SC3)
    # output_homogeneity[0,3] = numpy.sum(class_pcc_AC1)
    # output_homogeneity[1,3] = numpy.sum(class_pcc_AC2)
    # output_homogeneity[2,3] = numpy.sum(class_pcc_AC3)
    output_homogeneity[0,4]=numpy.sum(class_pcc_mani1)
    output_homogeneity[1,4] = numpy.sum(class_pcc_mani2)
    output_homogeneity[2,4] = numpy.sum(class_pcc_mani3)
    output_homogeneity=output_homogeneity+contrast_homo#test
    scio.savemat("../homo_"+str(nClass)+"_R_HCP.mat",{'output_homogeneity':output_homogeneity})
    contrast_output = scio.loadmat("../"+str(nClass)+"_R_contrast.mat")
    contrast_output = contrast_output['output']

    # k=KMeans(n_clusters=nClass,n_init=10)
    # group=k.fit(FC1)
    # idx_kmeans1=group.labels_
    # group = k.fit(FC2)
    # idx_kmeans2 = group.labels_
    # group = k.fit(FC3)
    # idx_kmeans3 = group.labels_
    #
    # sum_FC2 = numpy.zeros((batch_size, 400))
    # ave_FC2 = numpy.zeros((n_train_samples, 400))
    # for i in range(int(n_train_batches)):
    #     sum_FC2 = sum_FC2 + FC2[i * batch_size:(i + 1) * batch_size]
    # for i in range(int(n_train_batches)):
    #     ave_FC2[i * batch_size:(i + 1) * batch_size] = (sum_FC2 - FC2[i * batch_size:(i + 1) * batch_size]) / 24
    # group = k.fit(ave_FC2)
    # ave_kmeans = group.labels_
    # dif_acc_kmeans = numpy.zeros(batch_num)
    # for i in range(batch_num):
    #     dif_acc_kmeans[i] = \
    #     acc(ave_kmeans[i * batch_size:(i + 1) * batch_size], idx_kmeans2[i * batch_size:(i + 1) * batch_size])[0]
    #
    # print('a')
    #
    # k=SpectralClustering(n_clusters=nClass,n_init=10)
    # group=k.fit(FC1)
    # idx_SC1=group.labels_
    # group = k.fit(FC2)
    # idx_SC2 = group.labels_
    # group = k.fit(FC3)
    # idx_SC3 = group.labels_
    #
    # group = k.fit(ave_FC2)
    # ave_SC = group.labels_
    # dif_acc_SC = numpy.zeros(batch_num)
    # for i in range(batch_num):
    #     dif_acc_SC[i] = \
    #         acc(ave_SC[i * batch_size:(i + 1) * batch_size], idx_SC2[i * batch_size:(i + 1) * batch_size])[0]
    # print('b')
    #
    #
    # k=AgglomerativeClustering(n_clusters=nClass)
    # group=k.fit(FC1)
    # idx_AC1=group.labels_
    # group = k.fit(FC2)
    # idx_AC2 = group.labels_
    # group = k.fit(FC3)
    # idx_AC3 = group.labels_
    #
    # group = k.fit(ave_FC2)
    # ave_AC = group.labels_
    # dif_acc_AC = numpy.zeros(batch_num)
    # for i in range(batch_num):
    #     dif_acc_AC[i] = \
    #         acc(ave_AC[i * batch_size:(i + 1) * batch_size], idx_AC2[i * batch_size:(i + 1) * batch_size])[0]
    # print('c')

    # class_pcc1 = homogeneity(idx_array, batch_size, nClass)
    # class_pcc2 = homogeneity(idx_array2, batch_size, nClass)
    # class_pcc3 = homogeneity(idx_array3, batch_size, nClass)
    # class_pcc_kmeans2 = homogeneity(idx_kmeans2, batch_size, nClass)
    # class_pcc_kmeans3 = homogeneity(idx_kmeans3, batch_size, nClass)
    # class_pcc_SC2 = homogeneity(idx_SC2, batch_size, nClass)
    # class_pcc_SC3 = homogeneity(idx_SC3, batch_size, nClass)
    # class_pcc_AC2 = homogeneity(idx_AC2, batch_size, nClass)
    # class_pcc_AC3 = homogeneity(idx_AC3, batch_size, nClass)


    # ave_idx_kmeans2=get_individual_index(idx_kmeans2, n_train_samples, batch_size, nClass)
    # ave_idx_kmeans3 = get_individual_index(idx_kmeans3, n_train_samples, batch_size, nClass)
    # ave_idx_SC2 = get_individual_index(idx_SC2, n_train_samples, batch_size, nClass)
    # ave_idx_SC3 = get_individual_index(idx_SC3, n_train_samples, batch_size, nClass)
    # ave_idx_AC2 = get_individual_index(idx_AC2, n_train_samples, batch_size, nClass)
    # ave_idx_AC3 = get_individual_index(idx_AC3, n_train_samples, batch_size, nClass)
    print('d')


    result = numpy.zeros((batch_num,91,109,91))
    result2 = numpy.zeros((test_num,91,109,91))
    result3 = numpy.zeros((test_num,91,109,91))
    # result2_kmeans = numpy.zeros((batch_num,91,109,91))
    # result3_kmeans = numpy.zeros((batch_num,91,109,91))
    # result2_SC = numpy.zeros((batch_num,91,109,91))
    # result3_SC = numpy.zeros((batch_num,91,109,91))
    # result2_AC = numpy.zeros((batch_num,91,109,91))
    # result3_AC = numpy.zeros((batch_num,91,109,91))
    for j in range(batch_num):
        for i in range(batch_size):
            result[j,spacedata[i, 0], spacedata[i, 1], spacedata[i, 2]] = idx_array[i+j*batch_size] + 1
    for j in range(test_num):
        for i in range(batch_size):
            result2[j,spacedata[i , 0], spacedata[i , 1], spacedata[i , 2]] = idx_array2[i+j*batch_size]+1
            result3[j,spacedata[i , 0], spacedata[i , 1], spacedata[i , 2]] = idx_array3[i+j*batch_size]+1
            # result2_kmeans[j,spacedata[i, 0], spacedata[i, 1], spacedata[i, 2]] = idx_kmeans2[i+j*batch_size] + 1
            # result3_kmeans[j,spacedata[i, 0], spacedata[i, 1], spacedata[i, 2]] = idx_kmeans3[i+j*batch_size] + 1
            # result2_SC[j,spacedata[i, 0], spacedata[i, 1], spacedata[i, 2]] = idx_SC2[i+j*batch_size] + 1
            # result3_SC[j,spacedata[i, 0], spacedata[i, 1], spacedata[i, 2]] = idx_SC3[i+j*batch_size] + 1
            # result2_AC[j,spacedata[i, 0], spacedata[i, 1], spacedata[i, 2]] = idx_AC2[i+j*batch_size] + 1
            # result3_AC[j,spacedata[i, 0], spacedata[i, 1], spacedata[i, 2]] = idx_AC3[i+j*batch_size] + 1
    print('e')



    #acc between groups
    ave_acc23=acc(ave_idx2,ave_idx3)[0]
    # ave_acc_kmeans=acc(ave_idx_kmeans2,ave_idx_kmeans3)[0]
    # ave_acc_SC=acc(ave_idx_SC2,ave_idx_SC3)[0]
    # ave_acc_AC = acc(ave_idx_AC2, ave_idx_AC3)[0]
    print('f')


    # plt.subplot(2,2,1)
    # plt.bar(range(4), [ave_acc23,ave_acc_kmeans,ave_acc_SC,ave_acc_AC],label='DCN-kmeans-SC-AC')
    # #plt.plot(range(4),[ave_acc23,ave_acc_kmeans,ave_acc_SC,ave_acc_AC],label='DCN-kmeans-SC-AC')
    # plt.legend()

    #acc between  25 persons
    ind_acc=numpy.zeros(test_num)
    ind_acc_kmeans=numpy.zeros(test_num)
    ind_acc_SC=numpy.zeros(test_num)
    ind_acc_AC=numpy.zeros(test_num)

    for i in range(test_num):
        ind_acc[i] = acc(idx_array2[i * batch_size:i * batch_size + batch_size - 1],
                         idx_array3[i * batch_size:i * batch_size + batch_size - 1])[0]
        # ind_acc_kmeans[i] = acc(idx_kmeans2[i * batch_size:i * batch_size + batch_size - 1],
        #                         idx_kmeans3[i * batch_size:i * batch_size + batch_size - 1])[0]
        # ind_acc_SC[i] = acc(idx_SC2[i * batch_size:i * batch_size + batch_size - 1],
        #                     idx_SC3[i * batch_size:i * batch_size + batch_size - 1])[0]
        # ind_acc_AC[i] = acc(idx_AC2[i * batch_size:i * batch_size + batch_size - 1],
        #                     idx_AC3[i * batch_size:i * batch_size + batch_size - 1])[0]
    # print('g')
    # plt.subplot(2, 2, 2)
    # plt.plot(range(test_num), ind_acc,label='DCN')
    # plt.plot(range(test_num), ind_acc_kmeans, label='kmeans')
    # plt.plot(range(test_num), ind_acc_SC, label='SC')
    # plt.plot(range(test_num), ind_acc_AC, label='AC')
    # plt.legend()

    space_continuity=numpy.zeros(batch_num)
    space_continuity2=numpy.zeros(test_num)
    space_continuity3 = numpy.zeros(test_num)
    space_continuity_kmeans2 = numpy.zeros(test_num)
    space_continuity_kmeans3 = numpy.zeros(test_num)
    space_continuity_SC2 = numpy.zeros(test_num)
    space_continuity_SC3 = numpy.zeros(test_num)
    space_continuity_AC2 = numpy.zeros(test_num)
    space_continuity_AC3 = numpy.zeros(test_num)


    for i in range(batch_num):
        space_continuity[i] = SC(result[i])[1]
    for i in range(test_num):
        space_continuity2[i] = SC(result2[i])[1]
        space_continuity3[i] = SC(result3[i])[1]
        # space_continuity_kmeans2[i] = SC(result2_kmeans[i])[1]
        # space_continuity_kmeans3[i] = SC(result3_kmeans[i])[1]
        # space_continuity_SC2[i] = SC(result2_SC[i])[1]
        # space_continuity_SC3[i] = SC(result3_SC[i])[1]
        # space_continuity_AC2[i] = SC(result2_AC[i])[1]
        # space_continuity_AC3[i] = SC(result3_AC[i])[1]
        print('j')
    s_c=(space_continuity2+space_continuity3)/2
    s_c_k=(space_continuity_kmeans2+space_continuity_kmeans3)/2
    s_c_s=(space_continuity_SC2+space_continuity_SC3)/2
    s_c_a=(space_continuity_AC2+space_continuity_AC3)/2
    # plt.subplot(2,2,3)
    # plt.plot(range(batch_num),s_c,label='DCN')
    # plt.plot(range(batch_num), s_c_k, label='kmeans')
    # plt.plot(range(batch_num), s_c_s, label='SC')
    # plt.plot(range(batch_num), s_c_a, label='AC')
    # plt.legend()
    print('h')
    contrast_pcc=scio.loadmat("../pcc_"+str(nClass)+"_R_contrast.mat")
    contrast_pcc=contrast_pcc['output_pcc']

    output_pcc=numpy.zeros((4,nClass))
    output_pcc[0,:]=class_pcc
    output_pcc[1,:]=contrast_pcc[1,:]
    output_pcc[2, :] = contrast_pcc[2, :]
    output_pcc[3, :] = contrast_pcc[3, :]
    # output_pcc[2,:]=class_pcc_SC1
    # output_pcc[3,:]=class_pcc_AC1
    scio.savemat("../pcc_"+str(nClass)+"_R_HCP.mat",{'output_pcc':output_pcc})

    output=numpy.zeros((4,4*test_num))
    output[0, 0:4] = numpy.hstack([ave_acc23,contrast_output[0,0:3]])#group reproduct
    output[1,:]=numpy.hstack([ind_acc, contrast_output[1,:]])#in individual
    output[2,:]=numpy.hstack([ave_acc, contrast_output[2,:]])#between individual
    output[3, :] = numpy.hstack([s_c, contrast_output[3, :]])

    # plt.subplot(2,2,4)
    # plt.bar(range(4), [mean1_1,mean1_2,mean1_3,mean1_4], label='DCN-kmeans-SC-AC')
    #plt.plot(range(4), [mean1_1,mean1_2,mean1_3,mean1_4], label='DCN-kmeans-SC-AC')
    #numpy.save("../6c_L_1epoch", output)
    scio.savemat("../"+str(nClass)+"_R_HCP.mat",{'output':output})
    print('j')
    # result = numpy.zeros((61, 73, 61))
    # result2 = numpy.zeros((61, 73, 61))
    # result3 = numpy.zeros((61, 73, 61))
    # for i in range(batch_size):
    #     result[ spacedata[i, 0], spacedata[i, 1], spacedata[i, 2]] = idx[i] + 1
    #     result2[ spacedata[i, 0], spacedata[i, 1], spacedata[i, 2]] = idx2[i] + 1
    #     result3[ spacedata[i, 0], spacedata[i, 1], spacedata[i, 2]] = idx3[i] + 1


    #scio.savemat("../result.mat", {'result': result})
    #scio.savemat("../result2.mat", {'result2': result2})
    #scio.savemat("../result3.mat", {'result3': result3})


#    err = numpy.mean(d)
#    print >> sys.stderr, ('Average squared reconstruction error: %.4f' % err)
    end_time = timeit.default_timer()
    #ypred = idx
    #ave_index = numpy.zeros((batch_size, nClass), dtype=numpy.float32)
    #for i in range(n_train_samples):
        #ave_index[i % batch_size, idx[i]] = ave_index[i % batch_size, idx[i]] + 1
    #ave_index = ave_index / n_train_batches


    #nmi = metrics.normalized_mutual_info_score(label_true, ypred)
    #print ('NMI for deep clustering: %.2f' % (nmi),file=sys.stderr)

    #ari = metrics.adjusted_rand_score(label_true, ypred)
    #print ('ARI for deep clustering: %.2f' % (ari),file=sys.stderr)

    #try:
        #ac = acc(ypred, label_true)
    #except AssertionError:
        #ac = 0
        #print('Number of predicted cluster mismatch with ground truth.')

    #print ('ACC for deep clustering: %.2f' % (ac),file=sys.stderr)

    config = {'lbd': lbd,
              'beta': beta,
              'spaceweight' : spaceweight,
              'groupweight' : groupweight,
              'pretraining_epochs': pretraining_epochs,
              'pretrain_lr': pretrain_lr_base,
              'mu': mu,
              'finetune_lr': finetune_lr,
              'training_epochs': training_epochs,
              'dataset': dataset,
              'batch_size': batch_size,
              'nClass': nClass,
              'hidden_dim': hidden_dim}
    results = {'result': res_metrics}

    network = [param.get_value() for param in sdc.W] + \
              [param.get_value() for param in sdc.bias]

    package = {'config': config,
               'results': results,
               'network': network}
    with gzip.open(save_file, 'wb') as f:
        cPickle.dump(package, f,-1) #protocol=cPickle.HIGHEST_PROTOCOL)

    os.chdir(working_dir)
    print ('The training code for file ' +
                          os.path.split(__file__)[1] +
                          ' ran for %.2fm' % ((end_time - start_time) / 60.),file=sys.stderr)

    # clear variables
    train_set_x.set_value(numpy.zeros((0,)*train_set_x.get_value().ndim,
                                      dtype=train_set_x.get_value().dtype))
    train_set_y.set_value(numpy.zeros((0,)*train_set_y.get_value().ndim,
                                      dtype=train_set_y.get_value().dtype))

    plt.subplot(2,2,4)
    plot_cost(cost_reconst, cost_cluster, cost_space, cost_group, cost_total, epoch)
    #plot_cost(cost_reconst[10:51],cost_cluster[10:51],cost_space[10:51],cost_group[10:51],cost_total[10:51],40)
    plt.legend()


    #numpy.save("../idx1", idx)
    #numpy.save("../center_out6_L", center_out)

    sum_acc=sum(ind_acc)
    return ave_acc23,space_continuity2,space_continuity3,sum_acc

K=2
trials = 1
batch_num=80
test_num=20


filename = 'mnist_dcn.pkl.gz'
path = './data/'
dataset = "../test/FCtrain_R_HCP.mat"



# perform DCN

#  need to train with 250 epochs of layerwise, and 250 epochs of end-end SAE
#  to get the initialization file with the following setting, takes a while

# config = {'Init': '',
#           'lbd':  1,  # reconstruction
#           'beta': 0,
#           'output_dir': 'MNIST_results',
#           'save_file': 'mnist_pre.pkl.gz',
#           'pretraining_epochs': 250,
#           'pretrain_lr_base': 0.0001,
#           'mu': 0.9,
#           'finetune_lr': 0.0001,
#           'training_epochs': 250,
#           'dataset': dataset,
#           'batch_size': 256,
#           'nClass': K,
#           'hidden_dim': [500, 500, 2000, 10],
#           'diminishing': False}

config = {'Init': '',#'mnist_pre.pkl.gz',
          'lbd':  100,  # reconstruction
          'beta': 100,
          'spaceweight' : 0.3,
          'groupweight' : 0,
          'pretraining_epochs':250,
          'pretrain_lr_base': 0.0001,
          'mu': 0.9,
          'finetune_lr': 0.00002,
          'training_epochs': 150,
          'dataset': dataset,
          'batch_size': 2058,
          'nClass': K,
          'hidden_dim': [256, 128, 64, 32],
          'diminishing': False,
          'beta2':100}

results = []
#SC("../jyx1.nii");
for i in range(trials):
    #res_metrics = test_SdC(**config)
    ave_acc23,space_continuity2,space_continuity3,sum_acc=test_SdC(**config)
    #results.append(res_metrics)
print('1')
#results_SAEKM = numpy.zeros((trials, 3))
#results_DCN = numpy.zeros((trials, 3))

#N = config['training_epochs']/5
#for i in range(trials):
    #results_SAEKM[i] = results[i][0]
    #results_DCN[i] = results[i][int(N)]
#SAEKM_mean = numpy.mean(results_SAEKM, axis=0)
#SAEKM_std = numpy.std(results_SAEKM, axis=0)
#DCN_mean = numpy.mean(results_DCN, axis=0)
#DCN_std = numpy.std(results_DCN, axis=0)

#results_all = numpy.concatenate((DCN_mean, DCN_std, SAEKM_mean, SAEKM_std),
                             #axis=0)
#print(results_all)
#numpy.savetxt('mnist_results.txt', results_all, fmt='%.3f')
print('program ends')

#SC("../jyx1.nii");