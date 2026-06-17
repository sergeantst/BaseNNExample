#include "pch.h"

#ifndef PH_BACKUPINTERFACE_INF_IMPL
#define PH_BACKUPINTERFACE_INF_IMPL
#include "DLPH_BackupInterface.h"

using namespace MemorySystem;


template <class T>
std::vector<T> MemorySystem::StringToVectorNumber(std::string Data, int Start, int End)
{
	std::vector<T> List;
	std::string FindNumber;
	for(int i=Start;i<End;i++)
	{
		if(Data[i]==';')
		{
			if (FindNumber.length() > 0) {
				const float FNumber = stof(FindNumber);
				List.push_back(std::isnan(FNumber)?0.001:FNumber);
				FindNumber.clear();
			}
		} else
		{
			//Check is number character or dot
			const bool bIsNumber = Data[i] == '0' || Data[i] == '1' || Data[i] == '2' || Data[i] == '3' || Data[i] == '4' || Data[i] == '5' || Data[i] == '6' || Data[i] == '7' || Data[i] == '8' || Data[i] == '9' || Data[i] == '.' || Data[i]=='-';
			if(bIsNumber)
			{
				FindNumber.push_back(Data[i]);
			}
		}
	}
	return List;
}


float MemorySystem::StringToSingleNumber(std::string Data, int Start, int End)
{
	float Result = 0.0f;
	std::string FindNumber;
	for (int i = Start; i < End; i++)
	{
		if (Data[i] == ';' || Data[i] == '\n' || i==End-1)
		{
			if (FindNumber.length() > 0) {
				Result= stof(FindNumber);
			}
			FindNumber.clear();
			break;
		}
		else
		{
			//Check is number character or dot
			const bool bIsNumber = Data[i] == '0' || Data[i] == '1' || Data[i] == '2' || Data[i] == '3' || Data[i] == '4' || Data[i] == '5' || Data[i] == '6' || Data[i] == '7' || Data[i] == '8' || Data[i] == '9' || Data[i] == '.';
			if (bIsNumber)
			{
				FindNumber.push_back(Data[i]);
			}
		}
	}
	return std::isnan(Result)?0.001:Result;
}


std::string PH_Kamus::ToQuadravigesimal(int Decimal)
{
	int index = 0;  // Initialize index of result
	char result[120];
	// Convert input number is given base by repeatedly
	// dividing it by base and taking remainder
	while (Decimal > 0)
	{
		result[index++] = reVal(Decimal % 24);
		Decimal /= 24;
	}
	result[index] = '\0';

	// Reverse the result
	StringRev(result);
	return result;
}

int PH_Kamus::FromQuadravigesimal(std::string Quadravigesimal)
{
	return toDecimal(Quadravigesimal, 24);
}

int PH_Kamus::ModulatedPhase(int NativeNumber)
{
	return (NativeNumber + 3);
}

int PH_Kamus::DemodulatedPhase(int ModulatedNumber)
{
	return (ModulatedNumber - 3);
}

int PH_Kamus::Encrypted(PHExperienceMemory MemoryCell)
{
	if(MemoryCell.bHaveSaveData)
	{
		
	}
	return 0;
}

void MemorySystem::UpdateExperience(PHExperienceMemory& MemoryItem, const std::string NameFile, const std::string MarkSign)
{
	//Use for string contain in file
	std::string fill;
	//Use for additional data
	std::string Additional;
	std::ifstream input(NameFile);
	copy(std::istream_iterator<char>{ input >> std::noskipws }, {}, back_inserter(fill));
	input.close();

	const int index = static_cast<int>(fill.find(std::string("\nInputState" + MarkSign + "\n")));
	if (index > -1)
	{
		const int Closing = static_cast<int>(fill.find(std::string("\nEnd" + MarkSign)) + 3 + MarkSign.length());
		fill.erase(index, (Closing - index+1));

		//Rewrite
		Additional.append("\nInputState" + MarkSign + "\n");
		//Transfer matrix to file
		for (int c = 0; c < MemoryItem.InputState.size(); c++)
		{
			Additional.append(std::to_string(MemoryItem.InputState[c]) + ";");
		}
		Additional.append("\n");
			
		
		Additional.append("\nCurrentAct" + MarkSign + '=' + std::to_string(MemoryItem.Action));
		Additional.append("\nPrior" + MarkSign + '=' + std::to_string(MemoryItem.TDError_Prior));
		Additional.append("\nConsequence" + MarkSign + '=' +std::to_string(MemoryItem.Consequence));
		Additional.append("\nNextState" + MarkSign + "\n");
		//Transfer matrix to file
		for (int c = 0; c < MemoryItem.NextState.size(); c++)
		{
			Additional.append(std::to_string(MemoryItem.NextState[c]) + ";");
		}
		Additional.append("\n");

		Additional.append("\nEnd" + MarkSign);
	}
	else {
		Additional.append("\nInputState" + MarkSign + "\n");
		//Transfer matrix to file
		for (int c = 0; c < MemoryItem.InputState.size(); c++)
		{
			Additional.append(std::to_string(MemoryItem.InputState[c]) + ";");
		}
		Additional.append("\n");

		Additional.append("\nCurrentAct" + MarkSign + '=' + std::to_string(MemoryItem.Action));
		Additional.append("\nPrior" + MarkSign + '=' + std::to_string(MemoryItem.TDError_Prior));
		Additional.append("\nConsequence" + MarkSign + '=' + std::to_string(MemoryItem.Consequence));
		Additional.append("\nNextState" + MarkSign + "\n");
		//Transfer matrix to file
		for (int c = 0; c < MemoryItem.NextState.size(); c++)
		{
			Additional.append(std::to_string(MemoryItem.NextState[c]) + ";");
		}
		Additional.append("\n");
		
		
		Additional.append("\nEnd" + MarkSign);
	}
	//Output 
	std::ofstream out(NameFile);
	out << fill + Additional;
	out.close();
}

PHExperienceMemory MemorySystem::LoadExperienceFromFile(std::string NameFile, const std::string MarkSign)
{
	MemorySystem::PHExperienceMemory Memory;
	std::string fill;
	std::ifstream input(NameFile);
	copy(std::istream_iterator<char>{ input >> std::noskipws }, {}, back_inserter(fill));
	const int index = static_cast<int>(fill.find(std::string("\nInputState" + MarkSign + "\n")));
	if (index > -1)
	{
		const int CurrentAct = static_cast<int>(fill.find("\nCurrentAct" + MarkSign));
		const int Prior = static_cast<int>(fill.find("\nPrior" + MarkSign));
		const int Consequence = static_cast<int>(fill.find("\nConsequence" + MarkSign));
		const int NextState = static_cast<int>(fill.find("\nNextState" + MarkSign + "\n"));
		const int Closing = static_cast<int>(fill.find(std::string("\nEnd" + MarkSign)));


		//Calculate data from input state
		const int IData = CalculateHowMany(fill, ";", (index + 11 + static_cast<int>(MarkSign.length())), CurrentAct);
		
		//Get input state
		std::vector<float> ExtractInputState = StringToVectorNumber<float>(fill, (index + 11 + static_cast<int>(MarkSign.length())), CurrentAct);
		if (IData == ExtractInputState.size()) {
			Memory.InputState = ExtractInputState;
		}

		//Current Action
		Memory.Action = static_cast<int>(StringToSingleNumber(fill, (CurrentAct + 11 + static_cast<int>(MarkSign.length())), Prior+1));
		Memory.TDError_Prior = StringToSingleNumber(fill, (Prior + 6 + static_cast<int>(MarkSign.length())), Consequence);
		//Reward
		Memory.Consequence = StringToSingleNumber(fill, (Consequence + 12 + static_cast<int>(MarkSign.length())), NextState);
	
		//----------------------------------------------------------------------------------------------------------------------
		//Calculate data from next state
		const int NData = CalculateHowMany(fill, ";", (NextState + 10 + static_cast<int>(MarkSign.length())), Closing);
	
		//Get next state
		std::vector<float> ExtractWeight = StringToVectorNumber<float>(fill, (NextState + 10 + static_cast<int>(MarkSign.length())), Closing);
		if (NData == ExtractWeight.size()) {
			Memory.NextState = ExtractWeight;
		}
	}
	return Memory;
}

/*
 *
 *
 *
 *
 *
 *
 *
 */

PHParameterMemory::PHParameterMemory()
{
}

void PHParameterMemory::Init(PH_Architecture Type,const std::string &PathNameFile, const std::string &NameOfAgent, const std::string &BlockNames, const std::string &NetworkNames, const int NeuronIDNum)
{
	TypeArchitectureMemory = Type;
	switch(Type)
	{
	case PH_Architecture::LongShortTerm:
		HiddenWeightMember.resize(4);
		InputWeightMember.resize(4);
		BiasesMember.resize(4);
		break;
	case PH_Architecture::MinimalGate:
		HiddenWeightMember.resize(2);
		InputWeightMember.resize(2);
		BiasesMember.resize(2);
		break;
	case PH_Architecture::DNN:
		HiddenWeightMember.resize(0);
		InputWeightMember.resize(1);
		BiasesMember.resize(1);
		break;
	}

	//File identity data
	this->PathNameFiles = PathNameFile;
	this->NameAgent = NameOfAgent;
	this->BlockName = BlockNames;
	this->NetworkName = NetworkNames;
	this->NeuronID = NeuronIDNum;
}

void PHParameterMemory::StoreParameter(const std::vector<PHMatrix2D> &HiddenWeight,const std::vector<PHMatrix2D> &InputWeight,const std::vector<PHVector> &Biases)
{
	this->HiddenWeightMember = HiddenWeight;
	this->InputWeightMember = InputWeight;
	this->BiasesMember = Biases;
	UpdateMemoryFile(*this, PathNameFiles, NameAgent, BlockName, NetworkName, NeuronID);
}

void PHParameterMemory::StoreParameter(const std::vector<PHMatrix2D> &Weights,const std::vector<PHVector> &Biases)
{
	this->InputWeightMember = Weights;
	this->BiasesMember = Biases;
	UpdateMemoryFile(*this, PathNameFiles, NameAgent, BlockName, NetworkName, NeuronID);
}

void PHParameterMemory::StoreParameter(const PHMatrix2D &InputWeight,const PHVector &Bias)
{
	this->InputWeightMember[0] = InputWeight;
	this->BiasesMember[0] = Bias;
	UpdateMemoryFile(*this, PathNameFiles, NameAgent, BlockName, NetworkName, NeuronID);
}

std::tuple<std::vector<PHMatrix2D>, std::vector<PHMatrix2D>, std::vector<PHVector>,PH_Architecture> PHParameterMemory::DownloadParameter(const std::string &PathNameFile, const std::string &NameOfAgent, const std::string &BlockNames, const std::string &NetworkNames, const int NeuronIDNum)
{
	std::tuple<std::vector<PHMatrix2D>, std::vector<PHMatrix2D>, std::vector<PHVector>,PH_Architecture> Result;
	if(TypeArchitectureMemory!=PH_Architecture::DNN)
	{
		const PHParameterMemory Temp = LoadCellFromFile(PathNameFile, NameOfAgent,BlockNames,NetworkNames,NeuronIDNum);
		this->HiddenWeightMember = Temp.HiddenWeightMember;
		this->InputWeightMember = Temp.InputWeightMember;
		this->BiasesMember = Temp.BiasesMember;
		this->TypeArchitectureMemory = Temp.TypeArchitectureMemory;
		Result = make_tuple(HiddenWeightMember, InputWeightMember, BiasesMember,TypeArchitectureMemory);
	}
	return Result;
}

std::tuple<PHMatrix2D,PHVector,PH_Architecture> PHParameterMemory::DownloadParameterForDNN(const std::string &PathNameFile, const std::string &NameOfAgent, const std::string &BlockNames, const std::string &NetworkNames, const int NeuronIDNum)
{
	std::tuple<PHMatrix2D, PHVector,PH_Architecture> Result;
	if(TypeArchitectureMemory==PH_Architecture::DNN)
	{
		const PHParameterMemory Temp=LoadCellFromFile(PathNameFile, NameOfAgent,BlockNames,NetworkNames,NeuronIDNum);
		this->HiddenWeightMember = Temp.HiddenWeightMember;
		this->InputWeightMember = Temp.InputWeightMember;
		this->BiasesMember = Temp.BiasesMember;
		this->TypeArchitectureMemory = Temp.TypeArchitectureMemory;
		Result = std::make_tuple( this->InputWeightMember[0], this->BiasesMember[0],this->TypeArchitectureMemory);
	}
	return Result;
}

PHParameterMemory& PHParameterMemory::operator=(const PHParameterMemory& Other)
{
	this->TypeArchitectureMemory = Other.TypeArchitectureMemory;
	this->HiddenWeightMember = Other.HiddenWeightMember;
	this->InputWeightMember = Other.InputWeightMember;
	this->BiasesMember = Other.BiasesMember;
	return *this;
}

void MemorySystem::UpdateMemoryFile(PHParameterMemory& MemoryCell,const std::string &PathNameFile, const std::string &NameAgent, const std::string &BlockName, const std::string &NetworkName, const int NeuronID)
{
	//Use for string contain in file
	std::string fill;
	//Use for additional data
	std::string Additional;
	std::ifstream input(PathNameFile);
	copy(std::istream_iterator<char>{ input >> std::noskipws }, {}, back_inserter(fill));
	input.close();
	const std::string Identity = "_"+ NameAgent + "_" + BlockName + "_" + NetworkName + std::to_string(NeuronID) + "_";
	int start_index = -1;

	if(MemoryCell.GetTypeArchitecture()!=PH_Architecture::DNN)
	{
		start_index = static_cast<int>(fill.find(std::string("\nHiddenWeight" + Identity)));
	} else
	{
		start_index = static_cast<int>(fill.find(std::string("\nInputWeight" + Identity)));
	}

	//IF INDEX MORE THAN -1 MEAN THE KEY IS AVAILABLE
	if (start_index > -1)
	{
		//Hidden Weight
		if (MemoryCell.GetTypeArchitecture() != PH_Architecture::DNN) {
			for (int i = 0; i < MemoryCell.GetHiddenWeight().size(); i++) {
				Additional.append("\nHiddenWeight" + Identity + std::to_string(i) + "\n");
				//Transfer matrix to file
				for (int r = 0; r < MemoryCell.GetHiddenWeight()[i].TotalRows; r++)
				{
					for (int c = 0; c < MemoryCell.GetHiddenWeight()[i].TotalColumns; c++)
					{
						Additional.append(std::to_string(MemoryCell.GetHiddenWeight()[i].GetElementOnIndex(r, c)) + ";");
					}
					Additional.append("\n");
				}
			}
		}


		//Input Weight
		for (int i = 0; i < MemoryCell.GetInputWeight().size(); i++) {
			Additional.append("\nInputWeight" + Identity + std::to_string(i) + "\n");
			//Transfer matrix to file
			for (int r = 0; r < MemoryCell.GetInputWeight()[i].TotalRows; r++)
			{
				for (int c = 0; c < MemoryCell.GetInputWeight()[i].TotalColumns; c++)
				{
					Additional.append(std::to_string(MemoryCell.GetInputWeight()[i].GetElementOnIndex(r, c)) + ";");
				}
				Additional.append("\n");
			}
		}

		//Biases
		for (int i = 0; i < MemoryCell.GetBiases().size(); i++) {
			Additional.append("\nBiases" + Identity + std::to_string(i) + "\n");
			//Transfer matrix to file
			for (int r = 0; r < MemoryCell.GetBiases()[i].size(); r++)
			{
				Additional.append(std::to_string(MemoryCell.GetBiases()[i][r]) + ";");
			}
			Additional.append("\n");
		}

		Additional.append("\nType Architecture"+Identity+"=" + ConvArch(MemoryCell.GetTypeArchitecture()));
		Additional.append("\nEnd" + Identity);
	}
	else {
		//Hidden Weight
		if (MemoryCell.GetTypeArchitecture() != PH_Architecture::DNN) {
			for (int i = 0; i < MemoryCell.GetHiddenWeight().size(); i++) {
				Additional.append("\nHiddenWeight" + Identity + std::to_string(i) + "\n");
				//Transfer matrix to file
				for (int r = 0; r < MemoryCell.GetHiddenWeight()[i].TotalRows; r++)
				{
					for (int c = 0; c < MemoryCell.GetHiddenWeight()[i].TotalColumns; c++)
					{
						Additional.append(std::to_string(MemoryCell.GetHiddenWeight()[i].GetElementOnIndex(r, c)) + ";");
					}
					Additional.append("\n");
				}
			}
		}

		//Input Weight
		for (int i = 0; i < MemoryCell.GetInputWeight().size(); i++) {
			Additional.append("\nInputWeight" + Identity + std::to_string(i) + "\n");
			//Transfer matrix to file
			for (int r = 0; r < (MemoryCell.GetInputWeight()[i].TotalRows); r++)
			{
				for (int c = 0; c < MemoryCell.GetInputWeight()[i].TotalColumns; c++)
				{
					Additional.append(std::to_string(MemoryCell.GetInputWeight()[i].GetElementOnIndex(r, c)) + ";");
				}
				Additional.append("\n");
			}
		}

		//Biases
		for (int i = 0; i < MemoryCell.GetBiases().size(); i++) {
			Additional.append("\nBiases" + Identity + std::to_string(i) + "\n");
			//Transfer matrix to file
			for (int c = 0; c < MemoryCell.GetBiases()[i].size(); c++)
			{
				Additional.append(std::to_string(MemoryCell.GetBiases()[i][c]) + ";");
			}
			Additional.append("\n");
		}

		Additional.append("\nType Architecture"+Identity+"=" + ConvArch(MemoryCell.GetTypeArchitecture()));
		Additional.append("\nEnd" + Identity);
	}

	if (start_index > -1) {
		const int Closing = static_cast<int>(fill.find(std::string("\nEnd" + Identity))+ Identity.length()) + 3;
		fill.erase(start_index, (Closing - start_index + 1));
	}
	std::ofstream out(PathNameFile);
	out << fill+Additional;
	out.close();
}



PHParameterMemory MemorySystem::LoadCellFromFile(const std::string &PathNameFile, const std::string &NameAgent, const std::string &BlockName, const std::string &NetworkName, const int NeuronID)
{
	MemorySystem::PHParameterMemory Memory;
	std::string fill;
	std::ifstream input(PathNameFile);
	copy(std::istream_iterator<char>{ input >> std::noskipws }, {}, back_inserter(fill));
	const std::string Identity = "_" + NameAgent + "_" + BlockName + "_" + NetworkName + std::to_string(NeuronID) + "_";
	const int index = static_cast<int>(fill.find(std::string("\nHiddenWeight" + Identity)));
	std::cout << std::endl << "Read Memory:"<<Identity;


	if (index > -1)
	{
		const int InputWeight = static_cast<int>(fill.find("\nInputWeight" + Identity));
		const int Biases = static_cast<int>(fill.find("\nBiases" + Identity+"0"));
		const int Type = static_cast<int>(fill.find("\nType Architecture" + Identity));
		const int Closing = static_cast<int>(fill.find(std::string("\nEnd" + Identity))+ Identity.length()) + 3;

		//HIDDEN WEIGHT
		const int HArray = CalculateHowMany(fill, "\nHiddenWeight" + Identity, index, InputWeight-1);
		//Calculate rows from hidden weight
		const int HRows = (CalculateHowMany(fill, "\n", (index + 14 + static_cast<int>(Identity.length())), InputWeight - 1)-(HArray-1)) / HArray;
		//Calculate columns from hidden weight
		const int HColumns = CalculateHowMany(fill, ";", (index + 14 + static_cast<int>(Identity.length())), InputWeight) / (HArray*HRows);
		
		//Get hidden weight
		std::vector<PHMatrix2D> HiddenWeightResult(HArray);
		for (int i = 0; i < HArray; i++) {
			if(i==HArray-1)
			{
				//If this is last array then the end is next section, "Input Weight"
				std::vector<float> ExtractHW = StringToVectorNumber<float>(fill, (FindString(fill, ("\nHiddenWeight" + Identity + std::to_string(i))) + 14 + static_cast<int>(Identity.length())), InputWeight);
				if (HRows * HColumns == ExtractHW.size()) {
					HiddenWeightResult[i].FillMatrixData(ExtractHW, HRows, HColumns);
				}
			} else
			{
				//If this is not last array then the end is next array
				std::vector<float> ExtractHW = StringToVectorNumber<float>(fill, (FindString(fill, ("\nHiddenWeight" + Identity + std::to_string(i))) + 14 + static_cast<int>(Identity.length())), FindString(fill, ("\nHiddenWeight" + Identity + std::to_string(i+1))));
				if (HRows * HColumns == ExtractHW.size()) {
					HiddenWeightResult[i].FillMatrixData(ExtractHW, HRows, HColumns);
				}
			}
		}
		Memory.SetHiddenWeight(HiddenWeightResult);

		//INPUT WEIGHT
		const int IArray = CalculateHowMany(fill, "\nInputWeight" + Identity, InputWeight, Biases-1);
		//Calculate rows from input state
		const int IRows = (CalculateHowMany(fill, "\n", (InputWeight + 13 + static_cast<int>(Identity.length())), Biases - 1)-(IArray-1))  / IArray;
		//Calculate columns from input state
		const int IColumns = CalculateHowMany(fill, ";", (InputWeight + 13 + static_cast<int>(Identity.length())), Biases) / (IArray*IRows);
		
		//Get input state
		std::vector<PHMatrix2D> InputWeightResult(IArray);
		for (int i = 0; i < IArray; i++) {
			if (i == IArray - 1)
			{
				//If this is last array then the end is next section, "Biases"
				std::vector<float> ExtractIW = StringToVectorNumber<float>(fill, (FindString(fill, ("\nInputWeight" + Identity + std::to_string(i))) + 13 + static_cast<int>(Identity.length())), Biases);
				if (IRows * IColumns == ExtractIW.size()) {
					InputWeightResult[i].FillMatrixData(ExtractIW, IRows, IColumns);
				}
			}
			else
			{
				//If this is not last array then the end is next array
				std::vector<float> ExtractIW = StringToVectorNumber<float>(fill, (FindString(fill, ("\nInputWeight" + Identity + std::to_string(i))) + 13 + static_cast<int>(Identity.length())), FindString(fill, ("\nInputWeight" + Identity + std::to_string(i+1))));
				if (IRows * IColumns == ExtractIW.size()) {
					InputWeightResult[i].FillMatrixData(ExtractIW, IRows, IColumns);
				}
			}
		}
		Memory.SetInputWeight(InputWeightResult);


		//BIASES
		const int BArray = CalculateHowMany(fill, "\nBiases" + Identity, Biases - 1, Type - 1);
		//Calculate data from input state
		const int BData = CalculateHowMany(fill, ";", (Biases + 8 + static_cast<int>(Identity.length())), Type) / BArray;
	
		//Get input state
		std::vector<PHVector> BiasesResult(BArray);
		for (int i = 0; i < BArray; i++) {
			if (i == BArray - 1)
			{
				//If this is last array then the end is next section, "Type Arch"
				std::vector<float> ExtractBiases = StringToVectorNumber<float>(fill, (FindString(fill, ("\nBiases" + Identity + std::to_string(i))) + 8 + static_cast<int>(Identity.length())), Type);
				if (BData == ExtractBiases.size()) {
					BiasesResult[i]=ExtractBiases;
				}
			}
			else
			{
				//If this is not last array then the end is next array
				std::vector<float> ExtractBiases = StringToVectorNumber<float>(fill, (FindString(fill, ("\nBiases" + Identity + std::to_string(i))) + 8 + static_cast<int>(Identity.length())), FindString(fill, ("\nBiases" + Identity + std::to_string(i+1))));
				if (BData == ExtractBiases.size()) {
					BiasesResult[i]=ExtractBiases;
				}
			}
		}
		Memory.SetBiases(BiasesResult);

		
		//Architecture
		std::string Arch;
		for (int i = (Type + 18 + static_cast<int>(Identity.length())); i < Closing; i++)
		{
			Arch.push_back(fill[i]);
		}
		Memory.SetTypeArchitecture(ConvStrToArch(Arch));
	} else
	{
		const int InputWeight = static_cast<int>(fill.find("\nInputWeight" + Identity + "0"));
		const int Biases = static_cast<int>(fill.find("\nBiases" + Identity));
		const int Type = static_cast<int>(fill.find("\nType Architecture" + Identity));
		const int Closing = static_cast<int>(fill.find(std::string("\nEnd" + Identity)) + 3 + static_cast<int>(Identity.length()));

		//INPUT WEIGHT
		const int IArray = CalculateHowMany(fill, "\nInputWeight" + Identity, InputWeight, Biases);
		//Calculate rows from input state
		const int IRows = CalculateHowMany(fill, "\n", (InputWeight + 13 + static_cast<int>(Identity.length())), Biases - 1)/ IArray;
		//Calculate columns from input state
		const int IColumns = CalculateHowMany(fill, ";", (InputWeight + 13 + static_cast<int>(Identity.length())), Biases)/IRows ;
		//Get input state
		std::vector<PHMatrix2D> InputWeightResult(IArray);
		for (int i = 0; i < IArray; i++) {
			if(i==IArray-1)
			{
				//If this is last array then the end is next section, "Biases"
				std::vector<float> ExtractIW = StringToVectorNumber<float>(fill, (InputWeight + 13 + static_cast<int>(Identity.length()) + (i * IColumns * IRows)), Biases);
				if (IRows * IColumns == ExtractIW.size()) {
					InputWeightResult[i].FillMatrixData(ExtractIW, IRows, IColumns);
				}
			} else
			{
				//If this is not last array then the end is next array
				std::vector<float> ExtractIW = StringToVectorNumber<float>(fill, (InputWeight + 13 + static_cast<int>(Identity.length()) + (i * IColumns * IRows)), FindString(fill, ("\nInputWeight" + Identity + std::to_string(i))));
				if (IRows * IColumns == ExtractIW.size()) {
					InputWeightResult[i].FillMatrixData(ExtractIW, IRows, IColumns);
				}
			}
		}
		Memory.SetInputWeight(InputWeightResult);


		//BIASES
		const int BArray = CalculateHowMany(fill, "\nBiases" + Identity, Biases-1, Type);
		//Calculate columns from input state
		const int BData = CalculateHowMany(fill, ";", (Biases + 8 + static_cast<int>(Identity.length())), Type) / BArray ;
		//Get input state
		std::vector<PHVector> BiasesResult(BArray);
		for (int i = 0; i < BArray; i++) {
			if(i==BArray-1)
			{
				//If this is last array then the end is next section, "Type Arch"
				std::vector<float> ExtractBiases = StringToVectorNumber<float>(fill, (Biases + 8 + static_cast<int>(Identity.length()) + (i * BData)), Type);
				if (BData == ExtractBiases.size()) {
					BiasesResult[i]= ExtractBiases;
				}
			} else
			{
				//If this is not last array then the end is next array
				std::vector<float> ExtractBiases = StringToVectorNumber<float>(fill, (Biases + 8 + static_cast<int>(Identity.length()) + (i * BData)), FindString(fill, ("\nBiases" + Identity + std::to_string(i))));
				if (BData == ExtractBiases.size()) {
					BiasesResult[i]= ExtractBiases;
				}
			}
		}
		Memory.SetBiases(BiasesResult);

		//Architecture
		std::string Arch;
		for (int i = (Type + 18 + static_cast<int>(Identity.length())); i < Closing; i++)
		{
			Arch.push_back(fill[i]);
		}
		Memory.SetTypeArchitecture(ConvStrToArch(Arch));
	}
	return Memory;
}



PHMemoryReplayExperience::PHMemoryReplayExperience()
{
}

int PHMemoryReplayExperience::TotalEmptySpaceMemoryExperience() const
{
	int TotalEmptySpace = 0;
	for(int i=0;i<PHReplayBufferMemSize;i++)
	{
		if(ExperienceMemoryModule[i].bHaveSaveData==false)
		{
			TotalEmptySpace += 1;
		}
	}
	return TotalEmptySpace;
}


void PHMemoryReplayExperience::SubmitMemoryExperience(const PHVector& InputStates, int ActionIndex,float TDError, float Consequence,const PHVector& NextStates)
{
	for(int i=(PHReplayBufferMemSize-1);i>0;i--)
	{
		ExperienceMemoryModule[i] = ExperienceMemoryModule[i-1];
	}
	ExperienceMemoryModule[0].InputState = InputStates;
	ExperienceMemoryModule[0].Action = ActionIndex;
	ExperienceMemoryModule[0].TDError_Prior = abs(TDError)+(1e-20f);
	ExperienceMemoryModule[0].Consequence = Consequence;
	ExperienceMemoryModule[0].NextState = NextStates;
	ExperienceMemoryModule[0].bHaveSaveData = true;

	//Sync all probability priority 
	CalculatePriorityProb();
}

bool PHMemoryReplayExperience::IsHaveThisExperienced(const PHVector& TestInputData, float ToleranceAccuracy)
{
	for (int counter = 0; counter < PHReplayBufferMemSize; counter++)
	{
		if (ExperienceMemoryModule[counter].bHaveSaveData)
		{
			if (ExperienceMemoryModule[counter].InputState.Compare(TestInputData, ToleranceAccuracy))
			{
				return true;
			}
		}
	}
	return false;
}

int PHMemoryReplayExperience::FindThisExperienced(const PHVector& TestInputData, float ToleranceAccuracy)
{
	for (int counter = (PHReplayBufferMemSize - 1); counter >= 0; counter--)
	{
		if (ExperienceMemoryModule[counter].bHaveSaveData)
		{
			if(ExperienceMemoryModule[counter].InputState.Compare(TestInputData,ToleranceAccuracy))
			{
				return counter;
				break;
			}
		}
	}
	return -1;
}

std::tuple<PHVector, int, float,float, PHVector> PHMemoryReplayExperience::FindThisDataAndReturnTuple(const PHVector& TestInputData,float ToleranceAccuracy)
{
	std::tuple<PHVector, int, float,float, PHVector> Result;
	if(IsHaveThisExperienced(TestInputData,ToleranceAccuracy))
	{
		const int Index = FindThisExperienced(TestInputData,ToleranceAccuracy);
		if (ExperienceMemoryModule[Index].bHaveSaveData)
		{
			Result = std::make_tuple(ExperienceMemoryModule[Index].InputState, ExperienceMemoryModule[Index].Action,ExperienceMemoryModule[Index].TDError_Prior,ExperienceMemoryModule[Index].Consequence, ExperienceMemoryModule[Index].NextState);
		}
	}
	return Result;
}

MemorySystem::PHExperienceMemory PHMemoryReplayExperience::FindThisDataAndReturnStruct(const PHVector& TestInputData,float ToleranceAccuracy)
{
	if (IsHaveThisExperienced(TestInputData, ToleranceAccuracy))
	{
		const int Index = FindThisExperienced(TestInputData, ToleranceAccuracy);
		if (ExperienceMemoryModule[Index].bHaveSaveData)
		{
			return ExperienceMemoryModule[Index];
		}
	}
	MemorySystem::PHExperienceMemory Empty;
	return Empty;
}

std::vector<MemorySystem::PHExperienceMemory> PHMemoryReplayExperience::GetRandomBatchReplayExperience(int NumData,bool bOptimalData) const
{
	std::vector<MemorySystem::PHExperienceMemory> BatchReplayBuffer((size_t)NumData);
	if (NumData < PHReplayBufferMemSize) {
		if (bOptimalData == false) {
			for (int i = 0; i < NumData; i++)
			{
				BatchReplayBuffer[i] = ExperienceMemoryModule[static_cast<int>(RandomFloat(0, PHReplayBufferMemSize))];
			}
		}
		else
		{
			std::vector<MemorySystem::PHExperienceMemory> ArrangeBuffer((size_t)PHReplayBufferMemSize);
			for (int i = 0; i < PHReplayBufferMemSize - 1; i++)
			{
				if (i > 0) {
					if (ArrangeBuffer[i - 1].bHaveSaveData && ArrangeBuffer[i - 1].Consequence < ExperienceMemoryModule[i].Consequence)
					{
						ArrangeBuffer[i] = ArrangeBuffer[i - 1];
						ArrangeBuffer[i - 1] = ExperienceMemoryModule[i];
					}
					else
					{
						ArrangeBuffer[i] = ExperienceMemoryModule[i];
					}
				}
				else
				{
					ArrangeBuffer[i] = ExperienceMemoryModule[i];
				}
			}

			//Input data
			for (int i = 0; i < NumData; i++)
			{
				BatchReplayBuffer[i] = ArrangeBuffer[i];
			}
		}
	}
	return BatchReplayBuffer;
}

std::vector<MemorySystem::PHExperienceMemory> PHMemoryReplayExperience::GetPrioritizedReplayExperience(int NumData) const
{
	std::vector<MemorySystem::PHExperienceMemory> BatchReplayBuffer((size_t)NumData);
	if (NumData < PHReplayBufferMemSize) {

			std::vector<MemorySystem::PHExperienceMemory> ArrangeBuffer((size_t)PHReplayBufferMemSize);
			for (int i = 0; i < PHReplayBufferMemSize; i++)
			{
				if (i > 0) {
					if (ArrangeBuffer[i - 1].bHaveSaveData && ArrangeBuffer[i - 1].ProbabilityPrior < ExperienceMemoryModule[i].ProbabilityPrior)
					{
						ArrangeBuffer[i] = ArrangeBuffer[i - 1];
						ArrangeBuffer[i - 1] = ExperienceMemoryModule[i];
					}
					else
					{
						ArrangeBuffer[i] = ExperienceMemoryModule[i];
					}
				}
				else
				{
					ArrangeBuffer[i] = ExperienceMemoryModule[i];
				}
			}

			//Input data
			for (int i = 0; i < NumData; i++)
			{
				BatchReplayBuffer[i] = ArrangeBuffer[i];
			}
		
	}
	return BatchReplayBuffer;
}

bool PHMemoryReplayExperience::OverwriteActionOnly(const PHVector& TestInputState, int NewAction)
{
	if(IsHaveThisExperienced(TestInputState,0.0f))
	{
		const int Index = FindThisExperienced(TestInputState, 0.0f);
		ExperienceMemoryModule[Index].Action = NewAction;
		return true;
	} else
	{
		PHVector RandomNextState(TestInputState.size());
		RandomNextState.InitializeWithGaussDist();
		SubmitMemoryExperience(TestInputState, NewAction,1e-20f, 0.0f, RandomNextState);
		return false;
	}
	return false;
}

bool PHMemoryReplayExperience::OverwriteNextStateOnly(const PHVector& TestInputState,const PHVector& NewNextState)
{
	if (IsHaveThisExperienced(TestInputState, 0.0f))
	{
		const int Index = FindThisExperienced(TestInputState, 0.0f);
		ExperienceMemoryModule[Index].NextState = NewNextState;
		return true;
	}
	else
	{
		SubmitMemoryExperience(TestInputState, 0,1e-20f, 0.0f, NewNextState);
		return false;
	}
	return false;
}

void PHMemoryReplayExperience::MonitoringMemoryCell()
{
	if(TotalEmptySpaceMemoryExperience()< (0.1*PHReplayBufferMemSize))
	{
		PanicClearingMemory();
	}
}

void PHMemoryReplayExperience::SaveExperienceMemoryToFile(const std::string& PathNameFile, const std::string& NameAgent)
{
	if (PHReplayWriteMem < PHReplayBufferMemSize)
	{
		for (int i = 0; i < (PHReplayWriteMem); i++)
		{
			WriteExperienceMemory(ExperienceMemoryModule[i], PathNameFile, NameAgent, i);
		}
	}
	else {
		for (int i = 0; i < (PHReplayBufferMemSize); i++)
		{
			WriteExperienceMemory(ExperienceMemoryModule[i], PathNameFile, NameAgent, i);
		}
	}
}

void PHMemoryReplayExperience::LoadExperienceMemoryFromFile(const std::string& PathNameFile, const std::string& NameAgent)
{
	if (ExperienceMemoryModule.size() == PHReplayBufferMemSize) {
		if(PHReplayWriteMem<PHReplayBufferMemSize)
		{
			for (int i = 0; i < PHReplayWriteMem; i++)
			{
				ExperienceMemoryModule[i] = ReadExperienceMemory(PathNameFile, NameAgent, i);
			}
		}
		else {
			for (int i = 0; i < PHReplayBufferMemSize; i++)
			{
				ExperienceMemoryModule[i] = ReadExperienceMemory(PathNameFile, NameAgent, i);
			}
		}
	}
}

void PHMemoryReplayExperience::WriteExperienceMemory(MemorySystem::PHExperienceMemory MemoryItem, const std::string& PathNameFile,const std::string& NameAgent,int MemoryID) const
{
	//Use for string contain in file
	std::string fill;
	//Use for additional data
	std::string Additional;
	std::ifstream input(PathNameFile);
	copy(std::istream_iterator<char>{ input >> std::noskipws }, {}, back_inserter(fill));
	input.close();
	
	const int index = static_cast<int>(fill.find(std::string("\nInputState" + NameAgent + std::to_string(MemoryID)+ "\n")));
	if (index > -1)
	{
		const int Closing = static_cast<int>(fill.find(std::string("\nEnd" + NameAgent)) + 3 + NameAgent.length() + std::to_string(MemoryID).length());
		fill.erase(index, (Closing - index + 1));

		//Rewrite
		Additional.append("\nInputState" + NameAgent + std::to_string(MemoryID) + "\n");
		//Transfer matrix to file
		for (int c = 0; c < MemoryItem.InputState.size(); c++)
		{
			Additional.append(std::to_string(MemoryItem.InputState[c]) + ";");
		}
		Additional.append("\n");

		Additional.append("\nCurrentAct" + NameAgent + std::to_string(MemoryID)+ '=' + std::to_string(MemoryItem.Action));
		Additional.append("\nPrior" + NameAgent + std::to_string(MemoryID)+ '=' + std::to_string(MemoryItem.TDError_Prior));
		Additional.append("\nConsequence" + NameAgent + std::to_string(MemoryID)+ '=' + std::to_string(MemoryItem.Consequence));
		Additional.append("\nNextState" + NameAgent + std::to_string(MemoryID) + "\n");
		//Transfer matrix to file
		for (int c = 0; c < MemoryItem.NextState.size(); c++)
		{
			Additional.append(std::to_string(MemoryItem.NextState[c]) + ";");
		}
		Additional.append("\n");
			
		
		Additional.append("\nbHaveSaveData" + NameAgent + std::to_string(MemoryID) + "=" + std::to_string(MemoryItem.bHaveSaveData));
		Additional.append("\nEnd" + NameAgent + std::to_string(MemoryID));
	}
	else {
		//Transfer matrix to file
		Additional.append("\nInputState" + NameAgent + std::to_string(MemoryID) + "\n");
		//Transfer matrix to file
		for (int c = 0; c < MemoryItem.InputState.size(); c++)
		{
			Additional.append(std::to_string(MemoryItem.InputState[c]) + ";");
		}
		Additional.append("\n");

		Additional.append("\nCurrentAct" + NameAgent + std::to_string(MemoryID) + '=' + std::to_string(MemoryItem.Action));
		Additional.append("\nPrior" + NameAgent + std::to_string(MemoryID) + '=' + std::to_string(MemoryItem.TDError_Prior));
		Additional.append("\nConsequence" + NameAgent + std::to_string(MemoryID) + '=' + std::to_string(MemoryItem.Consequence));
		//Transfer matrix to file
		Additional.append("\nNextState" + NameAgent + std::to_string(MemoryID) + "\n");
		//Transfer matrix to file
		for (int c = 0; c < MemoryItem.NextState.size(); c++)
		{
			Additional.append(std::to_string(MemoryItem.NextState[c]) + ";");
		}
		Additional.append("\n");

		Additional.append("\nbHaveSaveData" + NameAgent + std::to_string(MemoryID) + "=" + std::to_string(MemoryItem.bHaveSaveData));
		Additional.append("\nEnd" + NameAgent + std::to_string(MemoryID));
	}
	//Output 
	std::ofstream out(PathNameFile);
	out << fill + Additional;
	out.close();
}



MemorySystem::PHExperienceMemory PHMemoryReplayExperience::ReadExperienceMemory(const std::string& PathNameFile,const std::string& NameAgent,int MemoryID) const
{
	MemorySystem::PHExperienceMemory Memory;
	std::string fill;
	std::ifstream input(PathNameFile);
	copy(std::istream_iterator<char>{ input >> std::noskipws }, {}, back_inserter(fill));
	const int index = static_cast<int>(fill.find(std::string("\nInputState" + NameAgent + std::to_string(MemoryID) + "\n")));
	if (index > -1)
	{
		const int CurrentAct = static_cast<int>(fill.find("\nCurrentAct" + NameAgent + std::to_string(MemoryID)));
		const int Prior = static_cast<int>(fill.find("\nPrior" + NameAgent + std::to_string(MemoryID)));
		const int Consequence = static_cast<int>(fill.find("\nConsequence" + NameAgent + std::to_string(MemoryID)));
		const int NextState = static_cast<int>(fill.find("\nNextState" + NameAgent + std::to_string(MemoryID) + "\n"));
		const int HaveSave = static_cast<int>(fill.find("\nbHaveSaveData" + NameAgent + std::to_string(MemoryID)));
		const int Closing = static_cast<int>(fill.find(std::string("\nEnd" + NameAgent + std::to_string(MemoryID))));

		Memory.bHaveSaveData = static_cast<bool>(StringToSingleNumber(fill, (HaveSave + 14 + NameAgent.length() + std::to_string(MemoryID).length()), Closing));

		//Just only for memory cell which contains data
		if (Memory.bHaveSaveData) {
			//Calculate columns from input state
			const int IData = CalculateHowMany(fill, ";", (index + 11 + static_cast<int>(NameAgent.length())), CurrentAct);

			//Get input state
			PHVector InputState(IData);
			std::vector<float> ExtractInputState = StringToVectorNumber<float>(fill, (index + 11 + static_cast<int>(NameAgent.length())), CurrentAct);
			if (IData == ExtractInputState.size()) {
				Memory.InputState = InputState;
			}

			//Current Action
			Memory.Action = static_cast<int>(StringToSingleNumber(fill, (CurrentAct + 11 + static_cast<int>(NameAgent.length()) + std::to_string(MemoryID).length()), Prior + 1));
			//Prior
			Memory.TDError_Prior = StringToSingleNumber(fill, Prior + 6 + static_cast<int>(NameAgent.length()), Consequence);
			//Reward
			Memory.Consequence = StringToSingleNumber(fill, (Consequence + 12 + static_cast<int>(NameAgent.length())), NextState);


			//----------------------------------------------------------------------------------------------------------------------
			//Calculate columns from next state
			const int NData = CalculateHowMany(fill, ";", (NextState + 10 + static_cast<int>(NameAgent.length())), HaveSave);

			//Get next state
			PHVector NextS(NData);
			std::vector<float> ExtractWeight = StringToVectorNumber<float>(fill, (NextState + 10 + static_cast<int>(NameAgent.length())), HaveSave);
			if (NData == ExtractWeight.size()) {
				Memory.NextState = NextS;
			}
		}
	}
	return Memory;
}

void PHMemoryReplayExperience::CalculatePriorityProb()
{
	//CALCULATE TOTAL
	float TotalPriority = 0.0f;
	for(int i=0;i<PHReplayBufferMemSize;i++)
	{
		TotalPriority += powf(ExperienceMemoryModule[i].TDError_Prior,ExponentPER);
	}

	//CALCULATE PROB PER EXPERIENCE MEMORY
	for(int i=0;i<PHReplayBufferMemSize;i++)
	{
		ExperienceMemoryModule[i].ProbabilityPrior = powf(ExperienceMemoryModule[i].TDError_Prior,ExponentPER) / TotalPriority;
	}
}


void PHMemoryReplayExperience::SaveParameterToFile(PHParameterMemory& MemoryCell, const std::string& PathNameFile, const std::string& NameAgent, const std::string& BlockName, const std::string& NetworkName, const int NeuronID)
{
	//Use for string contain in file
	std::string fill;
	//Use for additional data
	std::string Additional;
	std::ifstream input(PathNameFile);
	getline(input, fill);
	input.close();
	const std::string Identity = "_" + NameAgent + "_" + BlockName + "_" + NetworkName + std::to_string(NeuronID) + "_";
	const int index = static_cast<int>(fill.find(std::string("\nHiddenWeight" + Identity)));
	if (index > -1)
	{
		const int Closing = static_cast<int>(fill.find(std::string("\nEnd" + Identity)) + 3 + Identity.length());
		fill.erase(index, (Closing - index+1));

		//Hidden Weight
		if (MemoryCell.GetTypeArchitecture() != PH_Architecture::DNN) {
			for (int i = 0; i < MemoryCell.GetHiddenWeight().size(); i++) {
				Additional.append("\nHiddenWeight" + Identity + std::to_string(i) + "\n");
				//Transfer matrix to file
				for (int r = 0; r < MemoryCell.GetHiddenWeight()[i].TotalRows; r++)
				{
					for (int c = 0; c < MemoryCell.GetHiddenWeight()[i].TotalColumns; c++)
					{
						Additional.append(std::to_string(MemoryCell.GetHiddenWeight()[i].GetElementOnIndex(r, c)) + ";");
					}
					Additional.append("\n");
				}
			}
		}

		//Input Weight
		for (int i = 0; i < MemoryCell.GetInputWeight().size(); i++) {
			Additional.append("\nInputWeight" + Identity + std::to_string(i) + "\n");
			//Transfer matrix to file
			for (int r = 0; r < MemoryCell.GetInputWeight()[i].TotalRows; r++)
			{
				for (int c = 0; c < MemoryCell.GetInputWeight()[i].TotalColumns; c++)
				{
					Additional.append(std::to_string(MemoryCell.GetInputWeight()[i].GetElementOnIndex(r, c)) + ";");
				}
				Additional.append("\n");
			}
		}

		//Biases
		for (int i = 0; i < MemoryCell.GetBiases().size(); i++) {
			Additional.append("\nBiases" + Identity + std::to_string(i) + "\n");
			//Transfer matrix to file
			for (int c = 0; c < MemoryCell.GetBiases()[i].size(); c++)
			{
				Additional.append(std::to_string(MemoryCell.GetBiases()[i][c]) + ";");
			}
			Additional.append("\n");
		}

		Additional.append("\nType Architecture" + Identity + "=" + ConvArch(MemoryCell.GetTypeArchitecture()));
		Additional.append("\nEnd" + Identity);
	}
	else {
		//Hidden Weight
		if (MemoryCell.GetTypeArchitecture() != PH_Architecture::DNN ) {
			for (int i = 0; i < MemoryCell.GetHiddenWeight().size(); i++) {
				Additional.append("\nHiddenWeight" + Identity + std::to_string(i) + "\n");
				//Transfer matrix to file
				for (int r = 0; r < MemoryCell.GetHiddenWeight()[i].TotalRows; r++)
				{
					for (int c = 0; c < MemoryCell.GetHiddenWeight()[i].TotalColumns; c++)
					{
						Additional.append(std::to_string(MemoryCell.GetHiddenWeight()[i].GetElementOnIndex(r, c)) + ";");
					}
					Additional.append("\n");
				}
			}
		}

		//Input Weight
		for (int i = 0; i < MemoryCell.GetInputWeight().size(); i++) {
			Additional.append("\nInputWeight" + Identity + std::to_string(i) + "\n");
			//Transfer matrix to file
			for (int r = 0; r < MemoryCell.GetInputWeight()[i].TotalRows; r++)
			{
				for (int c = 0; c < MemoryCell.GetInputWeight()[i].TotalColumns; c++)
				{
					Additional.append(std::to_string(MemoryCell.GetInputWeight()[i].GetElementOnIndex(r, c)) + ";");
				}
				Additional.append("\n");
			}
		}

		//Biases
		for (int i = 0; i < MemoryCell.GetBiases().size(); i++) {
			Additional.append("\nBiases" + Identity + std::to_string(i) + "\n");
			//Transfer matrix to file
			for (int c = 0; c < MemoryCell.GetBiases()[i].size(); c++)
			{
				Additional.append(std::to_string(MemoryCell.GetBiases()[i][c]) + ";");
			}
			Additional.append("\n");
		}

		Additional.append("\nType Architecture" + Identity + "=" + ConvArch(MemoryCell.GetTypeArchitecture()));
		Additional.append("\nEnd" + Identity);
	}

	std::ofstream out(PathNameFile);
	out << fill + Additional;
	out.close();
}

MemorySystem::PHParameterMemory PHMemoryReplayExperience::LoadParameterMemFromFile(const std::string& PathNameFile, const std::string& NameAgent, const std::string& BlockName, const std::string& NetworkName, const int NeuronID)
{
	MemorySystem::PHParameterMemory Memory;
	std::string fill;
	std::ifstream input(PathNameFile);
	copy(std::istream_iterator<char>{ input >> std::noskipws }, {}, back_inserter(fill));
	const std::string Identity = "_" + NameAgent + "_" + BlockName + "_" + NetworkName + std::to_string(NeuronID) + "_";
	const int index = static_cast<int>(fill.find(std::string("\nHiddenWeight" + Identity)));
	if (index > -1)
	{
		const int InputWeight = static_cast<int>(fill.find("\nInputWeight" + Identity + "0"));
		const int Biases = static_cast<int>(fill.find("\nBiases" + Identity + "0"));
		const int Type = static_cast<int>(fill.find("\nType Architecture" + Identity));
		const int Closing = static_cast<int>(fill.find(std::string("\nEnd" + Identity)) + 3 + Identity.length());

		//HIDDEN WEIGHT
		const int HArray = CalculateHowMany(fill, "\nHiddenWeight" + Identity, index, InputWeight - 1);
		//Calculate rows from hidden weight
		const int HRows = (CalculateHowMany(fill, "\n", (index + 14 + static_cast<int>(Identity.length())), InputWeight - 1) - (HArray - 1)) / HArray;
		//Calculate columns from hidden weight
		const int HColumns = CalculateHowMany(fill, ";", (index + 14 + static_cast<int>(Identity.length())), InputWeight) / (HArray * HRows);

		//Get hidden weight
		std::vector<PHMatrix2D> HiddenWeightResult(HArray);
		for (int i = 0; i < HArray; i++) {
			if (i == HArray - 1)
			{
				//If this is last array then the end is next section, "Input Weight"
				std::vector<float> ExtractHW = StringToVectorNumber<float>(fill, (FindString(fill, ("\nHiddenWeight" + Identity + std::to_string(i))) + 14 + static_cast<int>(Identity.length())), InputWeight);
				if (HRows * HColumns == ExtractHW.size()) {
					HiddenWeightResult[i].FillMatrixData(ExtractHW, HRows, HColumns);
				}
			}
			else
			{
				//If this is not last array then the end is next array
				std::vector<float> ExtractHW = StringToVectorNumber<float>(fill, (FindString(fill, ("\nHiddenWeight" + Identity + std::to_string(i))) + 14 + static_cast<int>(Identity.length())), FindString(fill, ("\nHiddenWeight" + Identity + std::to_string(i + 1))));
				if (HRows * HColumns == ExtractHW.size()) {
					HiddenWeightResult[i].FillMatrixData(ExtractHW, HRows, HColumns);
				}
			}
		}
		Memory.SetHiddenWeight(HiddenWeightResult);

		//INPUT WEIGHT
		const int IArray = CalculateHowMany(fill, "\nInputWeight" + Identity, InputWeight, Biases - 1);
		//Calculate rows from input state
		const int IRows = (CalculateHowMany(fill, "\n", (InputWeight + 13 + static_cast<int>(Identity.length())), Biases - 1) - (IArray - 1)) / IArray;
		//Calculate columns from input state
		const int IColumns = CalculateHowMany(fill, ";", (InputWeight + 13 + static_cast<int>(Identity.length())), Biases) / (IArray * IRows);

		//Get input state
		std::vector<PHMatrix2D> InputWeightResult(IArray);
		for (int i = 0; i < IArray; i++) {
			if (i == IArray - 1)
			{
				//If this is last array then the end is next section, "Biases"
				std::vector<float> ExtractIW = StringToVectorNumber<float>(fill, (FindString(fill, ("\nInputWeight" + Identity + std::to_string(i))) + 13 + static_cast<int>(Identity.length())), Biases);
				if (IRows * IColumns == ExtractIW.size()) {
					InputWeightResult[i].FillMatrixData(ExtractIW, IRows, IColumns);
				}
			}
			else
			{
				//If this is not last array then the end is next array
				std::vector<float> ExtractIW = StringToVectorNumber<float>(fill, (FindString(fill, ("\nInputWeight" + Identity + std::to_string(i))) + 13 + static_cast<int>(Identity.length())), FindString(fill, ("\nInputWeight" + Identity + std::to_string(i + 1))));
				if (IRows * IColumns == ExtractIW.size()) {
					InputWeightResult[i].FillMatrixData(ExtractIW, IRows, IColumns);
				}
			}
		}
		Memory.SetInputWeight(InputWeightResult);


		//BIASES
		const int BArray = CalculateHowMany(fill, "\nBiases" + Identity, Biases - 1, Type - 1);
		//Calculate columns from input state
		const int BData = CalculateHowMany(fill, ";", (Biases + 8 + static_cast<int>(Identity.length())), Type) / BArray;
		//Get input state
		std::vector<PHVector> BiasesResult(BArray);
		for (int i = 0; i < BArray; i++) {
			if (i == BArray - 1)
			{
				//If this is last array then the end is next section, "Type Arch"
				std::vector<float> ExtractBiases = StringToVectorNumber<float>(fill, (FindString(fill, ("\nBiases" + Identity + std::to_string(i))) + 8 + static_cast<int>(Identity.length())), Type);
				if (BData == ExtractBiases.size()) {
					BiasesResult[i] = ExtractBiases;
				}
			}
			else
			{
				//If this is not last array then the end is next array
				std::vector<float> ExtractBiases = StringToVectorNumber<float>(fill, (FindString(fill, ("\nBiases" + Identity + std::to_string(i))) + 8 + static_cast<int>(Identity.length())), FindString(fill, ("\nBiases" + Identity + std::to_string(i + 1))));
				if (BData == ExtractBiases.size()) {
					BiasesResult[i] = ExtractBiases;
				}
			}
		}
		Memory.SetBiases(BiasesResult);

		//Architecture
		std::string Arch;
		for (int i = (Type + 18 + static_cast<int>(Identity.length())); i < Closing; i++)
		{
			Arch.push_back(fill[i]);
		}
		Memory.SetTypeArchitecture(ConvStrToArch(Arch));
	}
	else
	{
		const int InputWeight = static_cast<int>(fill.find("\nInputWeight" + Identity + "0"));
		const int Biases = static_cast<int>(fill.find("\nBiases" + Identity + "0"));
		const int Type = static_cast<int>(fill.find("\nType Architecture" + Identity));
		const int Closing = static_cast<int>(fill.find(std::string("\nEnd" + Identity)) + 3 + Identity.length());

		//INPUT WEIGHT
		const int IArray = CalculateHowMany(fill, "\nInputWeight" + Identity, InputWeight, Biases);
		//Calculate rows from input state
		const int IRows = CalculateHowMany(fill, "\n", (InputWeight + 13 + static_cast<int>(Identity.length())), Biases - 1) / IArray;
		//Calculate columns from input state
		const int IColumns = CalculateHowMany(fill, ";", (InputWeight + 13 + static_cast<int>(Identity.length())), Biases) / IRows;
		//Get input state
		std::vector<PHMatrix2D> InputWeightResult(IArray);
		for (int i = 0; i < IArray; i++) {
			if (i == IArray - 1)
			{
				//If this is last array then the end is next section, "Biases"
				std::vector<float> ExtractIW = StringToVectorNumber<float>(fill, (InputWeight + 13 + static_cast<int>(Identity.length()) + (i * IColumns * IRows)), Biases);
				if (IRows * IColumns == ExtractIW.size()) {
					InputWeightResult[i].FillMatrixData(ExtractIW, IRows, IColumns);
				}
			}
			else
			{
				//If this is not last array then the end is next array
				std::vector<float> ExtractIW = StringToVectorNumber<float>(fill, (InputWeight + 13 + static_cast<int>(Identity.length()) + (i * IColumns * IRows)), FindString(fill, ("\nInputWeight" + Identity + std::to_string(i))));
				if (IRows * IColumns == ExtractIW.size()) {
					InputWeightResult[i].FillMatrixData(ExtractIW, IRows, IColumns);
				}
			}
		}
		Memory.SetInputWeight(InputWeightResult);


		//BIASES
		const int BArray = CalculateHowMany(fill, "\nBiases" + Identity, Biases - 1, Type - 1);
		//Calculate data from input state
		const int BData = CalculateHowMany(fill, ";", (Biases + 8 + static_cast<int>(Identity.length())), Type)/BArray;
		//Get input state
		std::vector<PHVector> BiasesResult(BData);
		for (int i = 0; i < BArray; i++) {
			if (i == BArray - 1)
			{
				//If this is last array then the end is next section, "Type Arch"
				std::vector<float> ExtractBiases = StringToVectorNumber<float>(fill, (Biases + 8 + static_cast<int>(Identity.length()) + (i * BData)), Type);
				if (BData == ExtractBiases.size()) {
					BiasesResult[i]=ExtractBiases;
				}
			}
			else
			{
				//If this is not last array then the end is next array
				std::vector<float> ExtractBiases = StringToVectorNumber<float>(fill, (Biases + 8 + static_cast<int>(Identity.length()) + (i * BData)), FindString(fill, ("\nBiases" + Identity + std::to_string(i))));
				if (BData == ExtractBiases.size()) {
					BiasesResult[i]= ExtractBiases;
				}
			}
		}
		Memory.SetBiases(BiasesResult);

		//Architecture
		std::string Arch;
		for (int i = (Type + 18 + static_cast<int>(Identity.length())); i < Closing; i++)
		{
			Arch.push_back(fill[i]);
		}
		Memory.SetTypeArchitecture(ConvStrToArch(Arch));
	}
	return Memory;
}


void PHMemoryReplayExperience::PanicClearingMemory()
{
	const float PercentageUse = (static_cast<float>(PHReplayBufferMemSize - TotalEmptySpaceMemoryExperience())) / static_cast<float>(PHReplayBufferMemSize);
	if(PercentageUse>=0.97f)
	{
		for(int counter=0;counter<(0.6*PHReplayBufferMemSize);)
		{
			if(ExperienceMemoryModule[counter].bHaveSaveData)
			{
				ExperienceMemoryModule[counter].ClearCell();
				counter+=1;
			}
		}
	}
}


int PHMemoryReplayExperience::TotalEmptyExperienceMemoryBytes()
{
	return TotalEmptySpaceMemoryExperience() * sizeof(PHExperienceMemory);
}

int PHMemoryReplayExperience::TotalUsedExperienceMemoryBytes()
{
	return (TotalUsedExperienceMemory()) * sizeof(PHExperienceMemory);
}

int PHMemoryReplayExperience::TotalUsedExperienceMemory() const
{
	int TotalUsedMem = 0;
	for(int i=0;i<PHReplayBufferMemSize;i++)
	{
		if(ExperienceMemoryModule[i].bHaveSaveData)
		{
			TotalUsedMem += 1;
		}
	}
	return TotalUsedMem;
}

float PHMemoryReplayExperience::ConvertBytesToMB_Binary(int Bytes)
{
	return (static_cast<float>(Bytes) / 1048576.0f);
}

float PHMemoryReplayExperience::ConvertBytesToGB_Binary(int Bytes)
{
	return (static_cast<float>(Bytes) / 1073741824.0f);
}




/*
 *
 *
 *
 *
 *
 *
 *
 *
 *
 */


#endif
