#pragma once

#ifndef PH_INF_CONVLAYER_H
#define PH_INF_CONVLAYER_H

#include "../Libraries/DLPH_ActModule.h"
#include "../Infrastructure/DLPH_BackupInterface.h"
#include "future"
#include "../Infrastructure/DLPH_Layer.h"
#include "omp.h"
#include "execution"


enum class PH_PoolLayer
{
	None,Max_Pool,Min_Pool,Avg_Pool	
};


//Class for convolutional neuron for 3D system
class  PH_Conv3D_Float
{
	int StackKernelSize;
	int RowsKernelSize;
	int ColumnsKernelSize;
	//Matrix for saving input data set
	PHMatrix3D_Float InputDataset;
	//Matrix for kernel convolutional network
	static PHMatrix3D_Float KernelData;
	//Matrix for save information from kernel output before add bias and activation function
	static PHMatrix3D_Float OutputKernel;

	int Stride;
protected:
	//Calculating output
	void CalculateKernelOutput();
public:
	PH_Conv3D_Float();
	//Initial kernel size. KernelDepth is stack of matrix, KernelRows is row of matrix and KernelColumns is column of matrix
	PH_Conv3D_Float(int KernelDepth, int KernelRows, int KernelColumns, int StrideSize = 1);
	//Initial kernel size. KernelDepth is stack of matrix, KernelRows is row of matrix and KernelColumns is column of matrix
	void Initialization(int KernelDepth,int KernelRows,int KernelColumns,int StrideSize=1);
	//Setup input data
	void SetInputData(const PHMatrix3D_Float& InputData);
	//processing output and get the result
	PHMatrix3D_Float GetOutputResult();
};




//Pooling layer for convolutional network with 3 dimension system
class  PH_PoolingConv_Float
{
	//Size stack of pooling filter
	int Stack;
	//Size row of pooling filter
	int Rows;
	//Size column of pooling filter
	int Columns;
	//Pooling layer type from this neuron
	PH_PoolLayer PoolType = PH_PoolLayer::None;


public:
	//Initialize neuron with input data from convolutional network and pooling type
	void Initialize(int StackSize, int RowsSize, int ColumnsSize, PH_PoolLayer PoolingType);
	//Calculate pooling with input pooling filter dimension Stack x Rows x Columns
	PHMatrix3D_Float CalculatePooling(const PHMatrix3D_Float& InputData);
};



//Class for convolutional neuron 
class  PH_Convolution
{
	int RowsKernelSize;
	int ColumnsKernelSize;
	//Matrix for saving input data set
	static PHMatrixColor_RGBA InputDataset;
	//Matrix for kernel convolutional network
	static PHMatrixColor_RGBA KernelData;
	//Matrix for save information from kernel output before add bias and activation function
	static PHMatrixColor_RGBA OutputKernel;

	int Stride;
protected:
	//Calculating output
	void CalculateKernelOutput();
public:
	PH_Convolution();
	//Initial kernel size. KernelDepth is stack of matrix, KernelRows is row of matrix and KernelColumns is column of matrix
	PH_Convolution(int KernelRows, int KernelColumns, int StrideSize = 1);
	//Initial kernel size. KernelDepth is stack of matrix, KernelRows is row of matrix and KernelColumns is column of matrix
	void Initialization(int KernelRows, int KernelColumns, int StrideSize = 1);
	//Setup input data
	void SetInputData(const PHMatrixColor_RGBA& InputData);
	//processing output and get the result
	PHMatrixColor_RGBA GetOutputResult();
};




//Pooling layer for convolutional network 
class  PH_PoolingConv 
{

	//Size row of pooling filter
	int Rows;
	//Size column of pooling filter
	int Columns;
	//Pooling layer type from this neuron
	PH_PoolLayer PoolType = PH_PoolLayer::None;


public:
	//Initialize neuron with input data from convolutional network and pooling type
	void Initialize(int RowsSize, int ColumnsSize, PH_PoolLayer PoolingType);
	//Calculate pooling with input pooling filter dimension Stack x Rows x Columns
	PHMatrixColor_RGBA CalculatePooling(const PHMatrixColor_RGBA& InputData);
};



#endif
