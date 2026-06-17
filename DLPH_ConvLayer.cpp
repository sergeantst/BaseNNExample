#include "pch.h"

#ifndef PH_CONV_LAYER_IMPL_CPP
#define PH_CONV_LAYER_IMPL_CPP
#include "DLPH_ConvLayer.h"

PHMatrix3D_Float PH_Conv3D_Float::KernelData;
PHMatrix3D_Float PH_Conv3D_Float::OutputKernel;

PH_Conv3D_Float::PH_Conv3D_Float()
{
}

PH_Conv3D_Float::PH_Conv3D_Float(int KernelDepth, int KernelRows, int KernelColumns, int StrideSize)
{
	this->Stride = StrideSize;
	KernelData.TotalStack = KernelDepth;
	KernelData.TotalRows = KernelRows;
	KernelData.TotalColumns = KernelColumns;
	KernelData.UpdateInitializeSize();

	KernelData.InitialAllElementsWithOne();
}

void PH_Conv3D_Float::Initialization(int KernelDepth, int KernelRows, int KernelColumns,int StrideSize)
{
	this->Stride = StrideSize;
	StackKernelSize = KernelDepth;
	RowsKernelSize = KernelRows;
	ColumnsKernelSize = KernelColumns;

	KernelData.TotalStack = KernelDepth;
	KernelData.TotalRows = KernelRows;
	KernelData.TotalColumns = KernelColumns;
	KernelData.UpdateInitializeSize();

	KernelData.InitialAllElementsWithCustomValue(0.1f);
}

void PH_Conv3D_Float::SetInputData(const PHMatrix3D_Float &InputData)
{
	if (KernelData.TotalStack != StackKernelSize || KernelData.TotalRows != RowsKernelSize || KernelData.TotalColumns != ColumnsKernelSize) {
		KernelData.TotalStack = StackKernelSize;
		KernelData.TotalRows = RowsKernelSize;
		KernelData.TotalColumns = ColumnsKernelSize;
		KernelData.UpdateInitializeSize();

		KernelData.InitialAllElementsWithCustomValue(0.1f);
	}
	InputDataset.Copy(InputData);
}

PHMatrix3D_Float PH_Conv3D_Float::GetOutputResult()
{
	PH_ActivationModule Activation;
	CalculateKernelOutput();
	return Activation.ReLU_ActivationFunction(OutputKernel);
}


void PH_Conv3D_Float::CalculateKernelOutput()
{
	OutputKernel.TotalStack = ((InputDataset.TotalStack - KernelData.TotalStack) / Stride) + 1;
	OutputKernel.TotalRows = ((InputDataset.TotalRows - KernelData.TotalRows) / Stride) + 1;
	OutputKernel.TotalColumns = ((InputDataset.TotalColumns - KernelData.TotalColumns) / Stride) + 1;
	OutputKernel.UpdateInitializeSize();

	#pragma omp parallel num_threads(8)
	{
		//THREAD 1
		#pragma omp single
		for (int s = 0; s < (OutputKernel.TotalStack/8); s++)
		{
			for (int r = 0; r < OutputKernel.TotalRows; r++)
			{
				for (int c = 0; c < (OutputKernel.TotalColumns); c++)
				{
					OutputKernel.SetDataOnSpecificLocation(CorePH::MatrixMultiplyMatrix(CorePH::ExtractVolumeMatrix(InputDataset, s, KernelData.TotalStack, r, KernelData.TotalRows, c, KernelData.TotalColumns), KernelData).TotalSumOfAllElement(), s, r, c);
				}
			}
		}

		//THREAD 2
		#pragma omp single
		for (int s = (OutputKernel.TotalStack / 8); s < (OutputKernel.TotalStack/4); s++)
		{
			for (int r = 0; r < OutputKernel.TotalRows; r++)
			{
				for (int c = 0; c < (OutputKernel.TotalColumns); c++)
				{
					OutputKernel.SetDataOnSpecificLocation(CorePH::MatrixMultiplyMatrix(CorePH::ExtractVolumeMatrix(InputDataset, s, KernelData.TotalStack, r, KernelData.TotalRows, c, KernelData.TotalColumns), KernelData).TotalSumOfAllElement(), s, r, c);
				}
			}
		}

		//THREAD 3
		#pragma omp single
		for (int s = (OutputKernel.TotalStack / 4); s < (3*OutputKernel.TotalStack / 8); s++)
		{
			for (int r = 0; r < OutputKernel.TotalRows; r++)
			{
				for (int c = 0; c < (OutputKernel.TotalColumns); c++)
				{
					OutputKernel.SetDataOnSpecificLocation(CorePH::MatrixMultiplyMatrix(CorePH::ExtractVolumeMatrix(InputDataset, s, KernelData.TotalStack, r, KernelData.TotalRows, c, KernelData.TotalColumns), KernelData).TotalSumOfAllElement(), s, r, c);
				}
			}
		}

		//THREAD 4
		#pragma omp single
		for (int s = (3*OutputKernel.TotalStack / 8); s < (OutputKernel.TotalStack/2); s++)
		{
			for (int r = 0; r < OutputKernel.TotalRows; r++)
			{
				for (int c = 0; c < (OutputKernel.TotalColumns); c++)
				{
					OutputKernel.SetDataOnSpecificLocation(CorePH::MatrixMultiplyMatrix(CorePH::ExtractVolumeMatrix(InputDataset, s, KernelData.TotalStack, r, KernelData.TotalRows, c, KernelData.TotalColumns), KernelData).TotalSumOfAllElement(), s, r, c);
				}
			}
		}

		//THREAD 5
		#pragma omp single
		for (int s = (OutputKernel.TotalStack/2); s < (5*OutputKernel.TotalStack / 8); s++)
		{
			for (int r = 0; r < OutputKernel.TotalRows; r++)
			{
				for (int c = 0; c < (OutputKernel.TotalColumns); c++)
				{
					OutputKernel.SetDataOnSpecificLocation(CorePH::MatrixMultiplyMatrix(CorePH::ExtractVolumeMatrix(InputDataset, s, KernelData.TotalStack, r, KernelData.TotalRows, c, KernelData.TotalColumns), KernelData).TotalSumOfAllElement(), s, r, c);
				}
			}
		}

		//THREAD 6
		#pragma omp single
		for (int s = (5*OutputKernel.TotalStack / 8); s < (3*OutputKernel.TotalStack / 4); s++)
		{
			for (int r = 0; r < OutputKernel.TotalRows; r++)
			{
				for (int c = 0; c < (OutputKernel.TotalColumns); c++)
				{
					OutputKernel.SetDataOnSpecificLocation(CorePH::MatrixMultiplyMatrix(CorePH::ExtractVolumeMatrix(InputDataset, s, KernelData.TotalStack, r, KernelData.TotalRows, c, KernelData.TotalColumns), KernelData).TotalSumOfAllElement(), s, r, c);
				}
			}
		}

		//THREAD 7
		#pragma omp single
		for (int s = (3*OutputKernel.TotalStack / 4); s < (7 * OutputKernel.TotalStack / 8); s++)
		{
			for (int r = 0; r < OutputKernel.TotalRows; r++)
			{
				for (int c = 0; c < (OutputKernel.TotalColumns); c++)
				{
					OutputKernel.SetDataOnSpecificLocation(CorePH::MatrixMultiplyMatrix(CorePH::ExtractVolumeMatrix(InputDataset, s, KernelData.TotalStack, r, KernelData.TotalRows, c, KernelData.TotalColumns), KernelData).TotalSumOfAllElement(), s, r, c);
				}
			}
		}

		//THREAD 8
		#pragma omp single
		for (int s = (7 * OutputKernel.TotalStack / 8); s < (OutputKernel.TotalStack); s++)
		{
			for (int r = 0; r < OutputKernel.TotalRows; r++)
			{
				for (int c = 0; c < (OutputKernel.TotalColumns); c++)
				{
					OutputKernel.SetDataOnSpecificLocation(CorePH::MatrixMultiplyMatrix(CorePH::ExtractVolumeMatrix(InputDataset, s, KernelData.TotalStack, r, KernelData.TotalRows, c, KernelData.TotalColumns), KernelData).TotalSumOfAllElement(), s, r, c);
				}
			}
		}
	}

		
		/*
		 * -----------------------------------------------------------------------------------------------------------------------
		 */
	

	//cout << endl << "Stack =" << OutputKernel.TotalStack<<" ;Row= "<<OutputKernel.TotalRows<<" ;Column= "<<OutputKernel.TotalColumns;
}



















/*
 *
 *  Pooling Layer
 *
 */

void PH_PoolingConv_Float::Initialize(int StackSize, int RowsSize, int ColumnsSize, PH_PoolLayer PoolingType)
{
	this->Stack = StackSize;
	this->Rows = RowsSize;
	this->Columns = ColumnsSize;
	PoolType = PoolingType;
}



PHMatrix3D_Float PH_PoolingConv_Float::CalculatePooling(const PHMatrix3D_Float& InputData)
{
	const int StackCalculation = InputData.TotalStack / Stack;
	const int RowsCalculation = InputData.TotalRows / Rows;
	const int ColumnsCalculation = InputData.TotalColumns / Columns;


	PHMatrix3D_Float Result(StackCalculation, RowsCalculation, ColumnsCalculation);
	Result.TotalStack = StackCalculation;
	Result.TotalRows = RowsCalculation;
	Result.TotalColumns = ColumnsCalculation;
	Result.UpdateInitializeSize();

	#pragma omp parallel num_threads(8)
	{
		//THREAD 1
		#pragma omp single
		for (int s = 0; s < ((InputData.TotalStack - Stack)/8); s += Stack)
		{
			for (int r = 0; r < (InputData.TotalRows - Rows); r += Rows)
			{
				for (int c = 0; c < ((InputData.TotalColumns - Columns)); c += Columns)
				{
					switch (PoolType)
					{
					case PH_PoolLayer::Max_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).Max(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::Min_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).Min(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::Avg_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).MeanAverage(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::None:
						break;
					}
				}
			}
		}


		//THREAD 2----------------------------------------------------------------------------------------------
		#pragma omp single
		for (int s = ((InputData.TotalStack - Stack)/8); s < ((InputData.TotalStack - Stack)/4); s += Stack)
		{
			for (int r = 0; r < (InputData.TotalRows - Rows); r += Rows)
			{
				for (int c = 0; c < ((InputData.TotalColumns - Columns)); c += Columns)
				{
					switch (PoolType)
					{
					case PH_PoolLayer::Max_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).Max(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::Min_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).Min(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::Avg_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).MeanAverage(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::None:
						break;
					}
				}
			}
		}

		//THREAD 3---------------------------------------------------------------------------------------------------
		#pragma omp single
		for (int s = ((InputData.TotalStack - Stack) / 4); s < (3*(InputData.TotalStack - Stack) / 8); s += Stack)
		{
			for (int r = 0; r < (InputData.TotalRows - Rows); r += Rows)
			{
				for (int c = 0; c < ((InputData.TotalColumns - Columns)); c += Columns)
				{
					switch (PoolType)
					{
					case PH_PoolLayer::Max_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).Max(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::Min_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).Min(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::Avg_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).MeanAverage(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::None:
						break;
					}
				}
			}
		}

		//THREAD 4-----------------------------------------------------------------------------------------------
		#pragma omp single
		for (int s = (3*(InputData.TotalStack - Stack) / 8); s < ((InputData.TotalStack - Stack)/2); s += Stack)
		{
			for (int r = 0; r < (InputData.TotalRows - Rows); r += Rows)
			{
				for (int c = 0; c < ((InputData.TotalColumns - Columns)); c += Columns)
				{
					switch (PoolType)
					{
					case PH_PoolLayer::Max_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).Max(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::Min_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).Min(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::Avg_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).MeanAverage(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::None:
						break;
					}
				}
			}
		}


		//THREAD 5--------------------------------------------------------------------------------------------------------
		#pragma omp single
		for (int s = ((InputData.TotalStack - Stack) / 2); s < (5*(InputData.TotalStack - Stack) / 8); s += Stack)
		{
			for (int r = 0; r < (InputData.TotalRows - Rows); r += Rows)
			{
				for (int c = 0; c < ((InputData.TotalColumns - Columns)); c += Columns)
				{
					switch (PoolType)
					{
					case PH_PoolLayer::Max_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).Max(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::Min_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).Min(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::Avg_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).MeanAverage(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::None:
						break;
					}
				}
			}
		}


		//THREAD 6----------------------------------------------------------------------------------------------
		#pragma omp single
		for (int s = (5*(InputData.TotalStack - Stack) / 8); s < (3*(InputData.TotalStack - Stack) / 4); s += Stack)
		{
			for (int r = 0; r < (InputData.TotalRows - Rows); r += Rows)
			{
				for (int c = 0; c < ((InputData.TotalColumns - Columns)); c += Columns)
				{
					switch (PoolType)
					{
					case PH_PoolLayer::Max_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).Max(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::Min_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).Min(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::Avg_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).MeanAverage(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::None:
						break;
					}
				}
			}
		}

		//THREAD 7---------------------------------------------------------------------------------------------------
		#pragma omp single
		for (int s = (3*(InputData.TotalStack - Stack) / 4); s < (7 * (InputData.TotalStack - Stack) / 8); s += Stack)
		{
			for (int r = 0; r < (InputData.TotalRows - Rows); r += Rows)
			{
				for (int c = 0; c < ((InputData.TotalColumns - Columns)); c += Columns)
				{
					switch (PoolType)
					{
					case PH_PoolLayer::Max_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).Max(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::Min_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).Min(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::Avg_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).MeanAverage(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::None:
						break;
					}
				}
			}
		}

		//THREAD 8-----------------------------------------------------------------------------------------------
		#pragma omp single
		for (int s = (7 * (InputData.TotalStack - Stack) / 8); s < ((InputData.TotalStack - Stack)); s += Stack)
		{
			for (int r = 0; r < (InputData.TotalRows - Rows); r += Rows)
			{
				for (int c = 0; c < ((InputData.TotalColumns - Columns)); c += Columns)
				{
					switch (PoolType)
					{
					case PH_PoolLayer::Max_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).Max(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::Min_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).Min(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::Avg_Pool:
						Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, s, Stack, r, Rows, c, Columns).MeanAverage(), (s / Stack), (r / Rows), (c / Columns));
						break;
					case PH_PoolLayer::None:
						break;
					}
				}
			}
		}
	}
	return Result;
}







PHMatrixColor_RGBA PH_Convolution::InputDataset;
PHMatrixColor_RGBA PH_Convolution::KernelData;
PHMatrixColor_RGBA PH_Convolution::OutputKernel;

PH_Convolution::PH_Convolution()
{
}

PH_Convolution::PH_Convolution(int KernelRows, int KernelColumns, int StrideSize)
{
	this->Stride = StrideSize;
	KernelData.Rows_Height = KernelRows;
	KernelData.Column_Width = KernelColumns;
	KernelData.UpdateInitializeSize();

	KernelData.InitialAllElementsWithOne();
}

void PH_Convolution::Initialization(int KernelRows, int KernelColumns, int StrideSize)
{
	this->Stride = StrideSize;
	RowsKernelSize = KernelRows;
	ColumnsKernelSize = KernelColumns;

	KernelData.Rows_Height = KernelRows;
	KernelData.Column_Width = KernelColumns;
	KernelData.UpdateInitializeSize();

	KernelData.InitialAllElementsWithCustomValue(0.1f);
}

void PH_Convolution::SetInputData(const PHMatrixColor_RGBA& InputData)
{
	if (KernelData.Rows_Height != RowsKernelSize || KernelData.Column_Width != ColumnsKernelSize) {
		KernelData.Rows_Height = RowsKernelSize;
		KernelData.Column_Width = ColumnsKernelSize;
		KernelData.UpdateInitializeSize();

		KernelData.InitialAllElementsWithCustomValue(0.1f);
	}
	InputDataset.Copy(InputData);
}

void PH_Convolution::CalculateKernelOutput()
{
	OutputKernel.Rows_Height = ((InputDataset.Rows_Height - KernelData.Rows_Height) / Stride) + 1;
	OutputKernel.Column_Width = ((InputDataset.Column_Width - KernelData.Column_Width) / Stride) + 1;
	OutputKernel.UpdateInitializeSize();

	#pragma omp parallel num_threads(8)
	{
		//THREAD 1 (RED 1)
		#pragma omp single
		for (int r = 0; r < (OutputKernel.Rows_Height/2); r++)
		{
			for (int c = 0; c < (OutputKernel.Column_Width); c++)
			{
				OutputKernel.SetDataOnSpecificLocation(CorePH::MatrixMultiplyMatrix(CorePH::ExtractVolumeMatrix(InputDataset, 0, r, KernelData.Rows_Height, c, KernelData.Column_Width), KernelData).TotalSumOfAllElement(),0,r,c);
			}
		}


		//THREAD 2 (RED 2)
		#pragma omp single
		for (int r = (OutputKernel.Rows_Height / 2); r < (OutputKernel.Rows_Height); r++)
		{
			for (int c = 0; c < (OutputKernel.Column_Width); c++)
			{
				OutputKernel.MatrixColor_Data[0][r][c] = CorePH::MatrixMultiplyMatrix(CorePH::ExtractVolumeMatrix(InputDataset, 0, r, KernelData.Rows_Height, c, KernelData.Column_Width), KernelData).TotalSumOfAllElement();
			}
		}


		//THREAD 3 (GREEN 1)
		#pragma omp single
		for (int r = 0; r < (OutputKernel.Rows_Height/2); r++)
		{
			for (int c = 0; c < (OutputKernel.Column_Width); c++)
			{
				OutputKernel.SetDataOnSpecificLocation(CorePH::MatrixMultiplyMatrix(CorePH::ExtractVolumeMatrix(InputDataset, 1, r, KernelData.Rows_Height, c, KernelData.Column_Width), KernelData).TotalSumOfAllElement(),1,r,c);
			}
		}


		//THREAD 4 (GREEN 2)
		#pragma omp single
		for (int r = (OutputKernel.Rows_Height / 2); r < (OutputKernel.Rows_Height); r++)
		{
			for (int c = 0; c < (OutputKernel.Column_Width); c++)
			{
				OutputKernel.MatrixColor_Data[1][r][c]=CorePH::MatrixMultiplyMatrix(CorePH::ExtractVolumeMatrix(InputDataset, 1, r, KernelData.Rows_Height, c, KernelData.Column_Width), KernelData).TotalSumOfAllElement();
			}
		}

		//THREAD 5 (BLUE 1)
		#pragma omp single
		for (int r = 0; r < (OutputKernel.Rows_Height/2); r++)
		{
			for (int c = 0; c < (OutputKernel.Column_Width); c++)
			{
				OutputKernel.SetDataOnSpecificLocation(CorePH::MatrixMultiplyMatrix(CorePH::ExtractVolumeMatrix(InputDataset, 2, r, KernelData.Rows_Height, c, KernelData.Column_Width), KernelData).TotalSumOfAllElement(),2,r,c);
			}
		}

		//THREAD 6 (BLUE 2)
		#pragma omp single
		for (int r = (OutputKernel.Rows_Height / 2); r < OutputKernel.Rows_Height; r++)
		{
			for (int c = 0; c < (OutputKernel.Column_Width); c++)
			{
				OutputKernel.MatrixColor_Data[2][r][c]=CorePH::MatrixMultiplyMatrix(CorePH::ExtractVolumeMatrix(InputDataset, 2, r, KernelData.Rows_Height, c, KernelData.Column_Width), KernelData).TotalSumOfAllElement();
			}
		}


		//THREAD 7 (ALPHA 1)
		#pragma omp single
		for (int r = 0; r < (OutputKernel.Rows_Height/2); r++)
		{
			for (int c = 0; c < (OutputKernel.Column_Width); c++)
			{
				OutputKernel.SetDataOnSpecificLocation(CorePH::MatrixMultiplyMatrix(CorePH::ExtractVolumeMatrix(InputDataset, 3, r, KernelData.Rows_Height, c, KernelData.Column_Width), KernelData).TotalSumOfAllElement(),3,r,c);
			}
		}



		//THREAD 8 (ALPHA 2)
		#pragma omp single
		for (int r = (OutputKernel.Rows_Height / 2); r < (OutputKernel.Rows_Height); r++)
		{
			for (int c = 0; c < (OutputKernel.Column_Width); c++)
			{
				OutputKernel.MatrixColor_Data[3][r][c]=CorePH::MatrixMultiplyMatrix(CorePH::ExtractVolumeMatrix(InputDataset, 3, r, KernelData.Rows_Height, c, KernelData.Column_Width), KernelData).TotalSumOfAllElement();
			}
		}
	}
}

PHMatrixColor_RGBA PH_Convolution::GetOutputResult()
{
	PH_ActivationModule Activation;
	CalculateKernelOutput();
	return Activation.ReLU_ActivationFunction(OutputKernel);
}







void PH_PoolingConv::Initialize(int RowsSize, int ColumnsSize, PH_PoolLayer PoolingType)
{
	this->Rows = RowsSize;
	this->Columns = ColumnsSize;
	PoolType = PoolingType;
}

PHMatrixColor_RGBA PH_PoolingConv::CalculatePooling(const PHMatrixColor_RGBA& InputData)
{
	const int RowsCalculation = InputData.Rows_Height / Rows;
	const int ColumnsCalculation = InputData.Column_Width / Columns;


	static PHMatrixColor_RGBA Result(RowsCalculation, ColumnsCalculation);
	if(Result.Rows_Height!=RowsCalculation || Result.Column_Width!=ColumnsCalculation)
	{
		Result.Column_Width = ColumnsCalculation;
		Result.Rows_Height = RowsCalculation;
		Result.UpdateInitializeSize();
	}


	#pragma omp parallel num_threads(8)
	{
		//THREAD 1 (RED 1)
		#pragma omp single
		for (int r = 0; r < ((InputData.Rows_Height - Rows)/2); r += Rows)
		{
			for (int c = 0; c < (InputData.Column_Width - Columns); c += Columns)
			{
				switch (PoolType)
				{
				case PH_PoolLayer::Max_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 0, r, Rows, c, Columns).Max(), 0, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::Min_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 0, r, Rows, c, Columns).Min(), 0, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::Avg_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 0, r, Rows, c, Columns).MeanAverage(), 0, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::None:
					break;
				}
			}
		}

		//THREAD 2 (RED 2)
		#pragma omp single
		for (int r = ((InputData.Rows_Height - Rows) / 2); r < (InputData.Rows_Height - Rows); r += Rows)
		{
			for (int c = 0; c < (InputData.Column_Width - Columns); c += Columns)
			{
				switch (PoolType)
				{
				case PH_PoolLayer::Max_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 0, r, Rows, c, Columns).Max(), 0, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::Min_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 0, r, Rows, c, Columns).Min(), 0, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::Avg_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 0, r, Rows, c, Columns).MeanAverage(), 0, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::None:
					break;
				}
			}
		}

		//THREAD 3 (GREEN 1)
		#pragma omp single
		for (int r = 0; r < ((InputData.Rows_Height - Rows)/2); r += Rows)
		{
			for (int c = 0; c < (InputData.Column_Width - Columns); c += Columns)
			{
				switch (PoolType)
				{
				case PH_PoolLayer::Max_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 1, r, Rows, c, Columns).Max(), 1, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::Min_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 1, r, Rows, c, Columns).Min(), 1, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::Avg_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 1, r, Rows, c, Columns).MeanAverage(), 1, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::None:
					break;
				}
			}
		}


		//THREAD 4 (GREEN 2)
		#pragma omp single
		for (int r = ((InputData.Rows_Height - Rows) / 2); r < (InputData.Rows_Height - Rows); r += Rows)
		{
			for (int c = 0; c < (InputData.Column_Width - Columns); c += Columns)
			{
				switch (PoolType)
				{
				case PH_PoolLayer::Max_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 1, r, Rows, c, Columns).Max(), 1, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::Min_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 1, r, Rows, c, Columns).Min(), 1, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::Avg_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 1, r, Rows, c, Columns).MeanAverage(), 1, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::None:
					break;
				}
			}
		}


		//THREAD 5 (BLUE 1)
		#pragma omp single
		for (int r = 0; r < ((InputData.Rows_Height - Rows)/2); r += Rows)
		{
			for (int c = 0; c < (InputData.Column_Width - Columns); c += Columns)
			{
				switch (PoolType)
				{
				case PH_PoolLayer::Max_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 2, r, Rows, c, Columns).Max(), 2, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::Min_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 2, r, Rows, c, Columns).Min(), 2, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::Avg_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 2, r, Rows, c, Columns).MeanAverage(), 2, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::None:
					break;
				}
			}
		}

		//THREAD 6 (BLUE 2)
		#pragma omp single
		for (int r = ((InputData.Rows_Height - Rows) / 2); r < (InputData.Rows_Height - Rows); r += Rows)
		{
			for (int c = 0; c < (InputData.Column_Width - Columns); c += Columns)
			{
				switch (PoolType)
				{
				case PH_PoolLayer::Max_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 2, r, Rows, c, Columns).Max(), 2, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::Min_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 2, r, Rows, c, Columns).Min(), 2, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::Avg_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 2, r, Rows, c, Columns).MeanAverage(), 2, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::None:
					break;
				}
			}
		}

		//THREAD 7 (ALPHA 1)
		#pragma omp single
		for (int r = 0; r < ((InputData.Rows_Height - Rows)/2); r += Rows)
		{
			for (int c = 0; c < (InputData.Column_Width - Columns); c += Columns)
			{
				switch (PoolType)
				{
				case PH_PoolLayer::Max_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 3, r, Rows, c, Columns).Max(), 3, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::Min_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 3, r, Rows, c, Columns).Min(), 3, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::Avg_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 3, r, Rows, c, Columns).MeanAverage(), 3, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::None:
					break;
				}
			}
		}


		//THREAD 8 (ALPHA 2)
		#pragma omp single
		for (int r = ((InputData.Rows_Height - Rows) / 2); r < (InputData.Rows_Height - Rows); r += Rows)
		{
			for (int c = 0; c < (InputData.Column_Width - Columns); c += Columns)
			{
				switch (PoolType)
				{
				case PH_PoolLayer::Max_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 3, r, Rows, c, Columns).Max(), 3, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::Min_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 3, r, Rows, c, Columns).Min(), 3, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::Avg_Pool:
					Result.SetDataOnSpecificLocation(CorePH::ExtractVolumeMatrix(InputData, 3, r, Rows, c, Columns).MeanAverage(), 3, (r / Rows), (c / Columns));
					break;
				case PH_PoolLayer::None:
					break;
				}
			}
		}
	}
	return Result;
}







#endif

