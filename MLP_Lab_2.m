
%weighted sum that goes into the activation function, v1= x.w11(1)+ b1(1)
%output from the hidden layer, y1= psi1( v1(1) 
%finally the weighted sum that goes into output:
% v1(2)= y1(1).w11(2) + y2(1).w12(2) + b1(2)
%output from output layer, y1(2) = psi2(v1(2))

% now we need to compare output and find error
% e= d-y, by this we need to update out weights
% delta w= eta(learning rate) . gradient . x(input)
% new weight = old weight +  eta.gradient. x
%loss gradient = e.(1-tanh2())
%loss gradient output= e
%loss gradient for hidden layer = derivative of activation function



clc;
clear;
close all;
x1 = 0.1 : 1/22 : 1;
d = (1 + 0.6*sin(2*pi*x/0.7) + 0.3*sin(2*pi*x)) / 2;
plot(x,d, 'b');
hold on;


%%assigning random values to weights

%hidden layer
w11_1= rand(1);
w21_1= rand(1);
w31_1= rand(1);
w41_1= rand(1);
b1_1=rand(1);
b2_1=rand(1);
b3_1=rand(1);
b4_1=rand(1);

%output layer
w11_2=rand(1);
w12_2=rand(1);
w13_2=rand(1);
w14_2=rand(1);
b1_2=rand(1);

%assigning learning rate
eta=0.1;

%writing our training loop
for j=1:50000
    for i=1:length(x)
        %weighted sum of hidden
        v1_1 = x(i)*w11_1 + b1_1;
        v2_1 = x(i)*w21_1 + b2_1;
        v3_1 = x(i)*w31_1 + b3_1;
        v4_1 = x(i)*w41_1 + b4_1;
        %activation function of hidden layer
        y1_1 = tanh(v1_1);
        y2_1 = tanh(v2_1);
        y3_1 = tanh(v3_1);
        y4_1 = tanh(v4_1);
        %weighted sum of output layer
        v1_2 = y1_1*w11_2 + y2_1*w12_2 +y3_1*w13_2+ y4_1*w14_2 + b1_2;
        %activation function of output layer
        y1_2 = v1_2;
        %output
        y= y1_2;
        %calculate the error
        e= d(i)-y;
        %updating weights
        %calculating loss gradient 
        delta1_2= e;%output layer
        %hidden layer gradient
        delta1_1= (1-tanh(v1_1)^2) * delta1_2 * w11_2;
        delta2_1= (1-tanh(v2_1)^2) * delta1_2 * w12_2;
        delta3_1= (1-tanh(v3_1)^2) * delta1_2 * w13_2;
        delta4_1= (1-tanh(v4_1)^2) * delta1_2 * w14_2;
        %updating output layer weights
        w11_2= w11_2 + eta*delta1_2*y1_1;
        w12_2= w12_2 + eta*delta1_2*y2_1;
        w13_2= w13_2 + eta*delta1_2*y3_1;
        w14_2= w14_2 + eta*delta1_2*y4_1;
        b1_2 = b1_2 + eta* delta1_2;
        %updating hidden layer weights
        w11_1= w11_1 + eta* delta1_1 *x(i);
        w21_1= w21_1 + eta* delta2_1 *x(i);
        w31_1= w31_1 + eta* delta3_1 *x(i);
        w41_1= w41_1 + eta* delta4_1 *x(i);
        b1_1 = b1_1 + eta* delta1_1;
        b2_1 = b2_1 + eta* delta2_1;
        b3_1 = b3_1 + eta* delta3_1;
        b4_1 = b4_1 + eta* delta4_1;

    end
end


%Testing
x_n = 0.1 : 1/52 : 1;
d_n = (1 + 0.6*sin(2*pi*x_n/0.7) + 0.3*sin(2*pi*x_n)) / 2;

y_new= zeros(size(x_n));
for i=1:length(x_n)
    %weighted sum of hidden
    v1_1 = x_n(i)*w11_1 + b1_1;
    v2_1 = x_n(i)*w21_1 + b2_1;
    v3_1 = x_n(i)*w31_1 + b3_1;
    v4_1 = x_n(i)*w41_1 + b4_1;
    %activation function of hidden layer
    y1_1 = tanh(v1_1);
    y2_1 = tanh(v2_1);
    y3_1 = tanh(v3_1);
    y4_1 = tanh(v4_1);
    %weighted sum of output layer
    v1_2 = y1_1*w11_2 + y2_1*w12_2 +y3_1*w13_2+ y4_1*w14_2 + b1_2;
    %activation function of output layer
    y1_2 = v1_2;
    %output
    y_new(i)= y1_2;
end
plot(x_n,y_new, 'r');



% extra we need hyperplane in 3d space for additional task