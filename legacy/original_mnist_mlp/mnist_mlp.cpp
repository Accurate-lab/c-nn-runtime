
#define _CRT_SECURE_NO_WARNINGS

#include<stdio.h>
#include<math.h>
#include<stdlib.h>
#include<assert.h>
#include<time.h>

#define LR 0.01
//#define float double

typedef struct matrix
{
	int rows = 0;
	int cols = 0;
	float* elements = NULL;
}Matrix, * MATRIX;

#pragma region 
void matrix_clean(MATRIX A);

void matrix_print(MATRIX A);

MATRIX matrix_initial(int r, int c);

void matrix_transpose1(MATRIX A);

MATRIX matrix_transpose2(MATRIX A);

void matrix_opration1(MATRIX A, float(*f)(float));

MATRIX matrix_opration2(MATRIX A, float(*f)(float));

MATRIX matrix_opration3(MATRIX A, MATRIX B, float(*f)(float, float));

MATRIX matrix_multiply(MATRIX A, MATRIX B);

MATRIX matrix_dot(MATRIX A, MATRIX B);
#pragma endregion
#pragma region 

float ReLU(float x);

float Sigmoid(float x);

float dSigmoid(float x);

float dRelU(float x);

MATRIX  Softmax(MATRIX A);

#pragma endregion 
#pragma region 

#pragma endregion
#pragma region 
void initialize_weights(MATRIX weights, float scale);

void initialize_biases(MATRIX biases, float value);

float minus(float x, float y);

float add(float x, float y);

float jud0(float a);

void update(MATRIX A, MATRIX dA);
#pragma endregion
#pragma region 
void fuzhi(MATRIX A, float* arr)
{
	for (int i = 0; i < A->cols * A->rows; i++)
	{
		A->elements[i] = arr[i];
	}
}
float mul2(float a)
{
	return 2 * a;
}
float mul3(float a, float b)
{
	return b * a;
}
void print(unsigned char picture[784])
{
	int threshold = 128;
	for (int y = 0; y < 28; y++)
	{
		for (int x = 0; x < 28; x++)
		{
			if (picture[y * 28 + x] < threshold)
				printf("  ");
			else
				printf("█ ");
		}
		putchar('\n');
	}
}
void pout(MATRIX A)
{
	for (int i = 0; i < A->rows;i++)
	{
		for (int j = 0; j < A->cols; j++)
		{
			printf("%f ", A->elements[i * A->cols + j]);
		}
		printf("\n");
	}
}
#pragma endregion

int main()
{
	/*============================================================/
				 W1                       W2
			 (784, 514)				  (514, 10)
	 ->     b1     ->    ->     b2    ->
	(1,784)	  (1, 514)	  (1, 514)	   (1,10)	    (10)

	//============================================================*/
	MATRIX I = matrix_initial(784, 1);
	MATRIX W1 = matrix_initial(114, 784);
	MATRIX b1 = matrix_initial(114, 1);
	MATRIX Z1 = matrix_initial(114, 1);
	MATRIX H = matrix_initial(114, 1);
	MATRIX W2 = matrix_initial(10, 114);
	MATRIX b2 = matrix_initial(10, 1);
	MATRIX Z2 = matrix_initial(10, 1);
	MATRIX O = matrix_initial(10, 1);
	int result = 0;
	int num = 0;


	MATRIX dW1 = matrix_initial(114, 784);
	MATRIX db1 = matrix_initial(114, 1);
	MATRIX dZ1 = matrix_initial(114, 1);
	MATRIX dH = matrix_initial(114, 1);
	MATRIX dW2 = matrix_initial(10, 114);
	MATRIX db2 = matrix_initial(10, 1);
	MATRIX dZ2 = matrix_initial(10, 1);


	MATRIX temp = matrix_initial(1, 1);
	MATRIX temp2 = matrix_initial(1, 1);
	matrix_clean(temp);
	matrix_clean(temp2);

	FILE* file1 = fopen("C:/Users/Lenovo/Desktop/123456/MNIST_data/train-images.idx3-ubyte", "rb");
	if (file1 == NULL)
	{
		perror("Failed to open file");
		return 1;
	}
	FILE* file2 = fopen("C:/Users/Lenovo/Desktop/123456/MNIST_data/train-labels.idx1-ubyte", "rb");
	if (file2 == NULL)
	{
		perror("Failed to open file");
		return 1;
	}

	fseek(file1, 16, SEEK_SET);
	fseek(file2, 8, SEEK_SET);
	unsigned char picture[784];

	initialize_biases(b1, 0.1);
	initialize_biases(b2, 0.1);
	initialize_weights(W1, 0.01);
	initialize_weights(W2, 0.01);

	for (int miku = 0; miku < 60000; miku++)
	{
		result = 0;
		size_t n = fread(picture, sizeof(unsigned char), 784, file1);
		/*if (n != 784)
		{
			perror("finish");
			fclose(file1);
			return 1;
		}
		*/
		unsigned char m;
		size_t v = fread(&m, sizeof(unsigned char), 1, file2);
		for (int i = 0; i < 784; i++)
		{
			I->elements[i] = picture[i] / 255.0;
		}

		matrix_clean(H);
		matrix_clean(Z1);
		matrix_clean(Z2);
		matrix_clean(O);

		temp = matrix_dot(W1, I);
		Z1 = matrix_opration3(temp, b1, add);
		matrix_clean(temp);

		H = matrix_opration2(Z1, ReLU);

		temp = matrix_dot(W2, H);
		Z2 = matrix_opration3(temp, b2, add);
		O = Softmax(Z2);
		matrix_clean(temp);

		for (int i = 0; i < 10; i++)
		{
			if (O->elements[i] > O->elements[result])
				result = i;
		}

		if (miku < 55000)
		{

			matrix_clean(dW1);
			matrix_clean(dW2);


			for (int i = 0; i < 10; i++)
				dZ2->elements[i] = O->elements[i];
			dZ2->elements[m] -= 1;


			temp = matrix_transpose2(H);
			dW2 = matrix_dot(dZ2, temp);
			matrix_clean(temp);


			for (int i = 0; i < dZ2->rows; i++)
			{
				db2->elements[i] = dZ2->elements[i];
			}


			temp = matrix_transpose2(W2);
			temp2 = matrix_dot(temp, dZ2);
			matrix_clean(temp);

			temp = matrix_opration2(H, dRelU);
			dZ1 = matrix_multiply(temp2, temp);
			matrix_clean(temp);
			matrix_clean(temp2);


			temp = matrix_transpose2(I);
			dW1 = matrix_dot(dZ1, temp);
			matrix_clean(temp);


			for (int i = 0; i < 114; i++)
			{
				db1->elements[i] = dZ1->elements[i];
			}



			update(W1, dW1);
			update(W2, dW2);
			update(b1, db1);
			update(b2, db2);
		}
		else
		{
			if (result == m)
			{
				num++;

			}
		}
		if (miku % 550 == 0 && miku <= 55000)
		{
			system("cls");
			printf("%d", miku / 550);
		}

	}
	/*============================================================
		   system("cls");
		   printf("dZ2\n");
		   pout(dZ2);
		   system("pause");

		   system("cls");
		   printf("dW2\n");
		   pout(dW2);
		   system("pause");

		   system("cls");
		   printf("db2\n");
		   pout(db2);
		   system("pause");

		   system("cls");
		   printf("dZ1\n");
		   pout(dZ1);
		   system("pause");

		   system("cls");
		   printf("dW1\n");
		   pout(dW1);
		   system("pause");


   //============================================================*/
	system("cls");
	printf("%d", num);
	fclose(file1);
	fclose(file2);
	return 0;

}
#pragma region 

float ReLU(float x)
{
	return x > 0 ? x : 0;
}

float Sigmoid(float x)
{
	return 1.0 / (1 + exp(-x));
}

float dSigmoid(float x)
{
	float a = Sigmoid(x);
	return a * (1 - a);
}
float dRelU(float x)
{
	return x > 0;
}
MATRIX Softmax(MATRIX A)
{
	MATRIX B = (MATRIX)malloc(sizeof(matrix));
	assert(B);
	B->elements = (float*)malloc(sizeof(float) * A->rows * A->cols);
	assert(B->elements);
	B->rows = A->rows;
	B->cols = A->cols;
	float sum = 0;
	for (int i = 0; i < A->rows; i++)
	{
		sum += exp(A->elements[i]);
	}
	for (int i = 0; i < A->rows; i++)
	{
		B->elements[i] = exp(A->elements[i]) / sum;
	}
	return B;
}
#pragma endregion
#pragma region 

void matrix_clean(MATRIX A)
{
	free(A->elements);
	free(A);
}

void matrix_print(MATRIX A)
{
	for (int i = 0; i < A->rows; i++)
	{
		for (int j = 0; j < A->cols; j++)
		{
			printf("%g\t", A->elements[i * A->cols + j]);
		}
		printf("\n");
	}
}

MATRIX matrix_initial(int r, int c)
{
	MATRIX A = (MATRIX)malloc(sizeof(matrix));
	assert(A);
	A->cols = c;
	A->rows = r;
	A->elements = (float*)malloc(sizeof(float) * r * c);
	return A;
}

void matrix_transpose1(MATRIX A)
{
	float* p = (float*)malloc(sizeof(float) * A->cols * A->rows);
	assert(p);
	int k = 0;
	for (int j = 0; j < A->rows; j++)
	{
		for (int i = 0; i < A->cols; i++)
		{
			p[i * A->rows + j] = A->elements[k];
			k++;
		}
	}
	free(A->elements);
	A->elements = p;
	A->rows = A->rows + A->cols;
	A->cols = A->rows - A->cols;
	A->rows = A->rows - A->cols;
}

MATRIX matrix_transpose2(MATRIX A)
{
	MATRIX B = (MATRIX)malloc(sizeof(matrix));
	assert(B);
	B->elements = (float*)malloc(sizeof(float) * A->cols * A->rows);
	assert(B->elements);

	int index = 0;
	for (int j = 0; j < A->cols; j++)
	{
		for (int i = 0; i < A->rows; i++)
		{

			B->elements[index++] = A->elements[i * A->cols + j];
		}
	}

	B->rows = A->cols;
	B->cols = A->rows;

	return B;
}

void matrix_opration1(MATRIX A, float(*f)(float))
{
	for (int i = 0; i < A->rows * A->cols; i++)
	{
		A->elements[i] = f(A->elements[i]);
	}
}

MATRIX matrix_opration2(MATRIX A, float(*f)(float))
{
	MATRIX B = (MATRIX)malloc(sizeof(matrix));
	assert(B);
	B->elements = (float*)malloc(sizeof(float) * A->cols * A->rows);
	assert(B->elements);
	for (int i = 0; i < A->rows * A->cols; i++)
	{
		B->elements[i] = f(A->elements[i]);
	}
	B->rows = A->rows;
	B->cols = A->cols;
	return B;
}

MATRIX matrix_opration3(MATRIX A, MATRIX B, float(*f)(float, float))
{
	MATRIX C = (MATRIX)malloc(sizeof(matrix));
	assert(C);
	C->elements = (float*)malloc(sizeof(float) * A->cols * A->rows);
	assert(C->elements);
	for (int i = 0; i < A->rows * A->cols; i++)
	{
		C->elements[i] = f(A->elements[i], B->elements[i]);
	}
	C->rows = A->rows;
	C->cols = A->cols;
	return C;
}

MATRIX matrix_multiply(MATRIX A, MATRIX B)
{
	MATRIX C = (MATRIX)malloc(sizeof(matrix));
	assert(C);
	C->elements = (float*)malloc(sizeof(float) * A->cols * A->rows);
	assert(C->elements);
	for (int i = 0; i < A->rows * A->cols; i++)
	{
		C->elements[i] = A->elements[i] * B->elements[i];
	}
	C->rows = A->rows;
	C->cols = A->cols;
	return C;
}

MATRIX matrix_dot(MATRIX A, MATRIX B)
{
	if (A->cols != B->rows)
		exit(-2);
	MATRIX C = (MATRIX)malloc(sizeof(matrix));
	assert(C);
	C->rows = A->rows;
	C->cols = B->cols;
	C->elements = (float*)malloc(sizeof(float) * C->cols * C->rows);
	assert(C->elements);
	for (int i = 0; i < C->rows; i++)
	{
		for (int j = 0; j < C->cols; j++)
		{
			C->elements[i * C->cols + j] = 0;
			for (int k = 0; k < A->cols; k++)
			{
				C->elements[i * C->cols + j] += A->elements[i * A->cols + k] * B->elements[k * B->cols + j];
			}
		}
	}
	return C;
}
#pragma endregion
#pragma region 

float minus(float x, float y)
{
	return x - y;
}

float add(float x, float y)
{
	return x + y;
}




void initialize_weights(MATRIX weights, float scale)
{
	srand(time(NULL));
	for (int i = 0; i < weights->rows * weights->cols; i++)
	{
		weights->elements[i] = ((float)rand() / RAND_MAX) * 2 * scale - scale;
	}
}

void initialize_biases(MATRIX biases, float value)
{
	for (int i = 0; i < biases->rows * biases->cols; i++)
	{
		biases->elements[i] = value;
	}
}
float jud0(float a)
{
	return a * (a > 0);
}

void update(MATRIX A, MATRIX dA)
{
	if (A->rows != dA->rows || A->cols != dA->cols)
		exit(-1);
	for (int i = 0; i < A->rows * A->cols; i++)
	{
		A->elements[i] = A->elements[i] - LR * dA->elements[i];
	}
}
#pragma endregion