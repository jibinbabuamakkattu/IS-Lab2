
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


x1_values = 0.1 : 1/22 : 1;
x2_values = 0.1 : 1/22 : 1;

n = 0;

for k = 1:length(x2_values)
    for i = 1:length(x1_values)
        n = n+1;
        x1(n) = x1_values(i);
        x2(n) = x2_values(k);

        d(n) = (1 + 0.6*sin(2*pi*x1(n)) + 0.3*sin(2*pi*x2(n)))/2;
    end
end



%%assigning random values to weights

%hidden layer
w11_1= rand(1);
w21_1= rand(1);
w31_1= rand(1);
w41_1= rand(1);

w12_1= rand(1);
w22_1= rand(1);
w32_1= rand(1);
w42_1= rand(1);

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


for j=1:500000
    
        for i=1:length(x1)
            %weighted sum of hidden
            v1_1 = x1(i)*w11_1 + x2(i)*w12_1 + b1_1;
            v2_1 = x1(i)*w21_1 +  x2(i)*w22_1 + b2_1;
            v3_1 = x1(i)*w31_1 + x2(i)*w32_1 +  b3_1;
            v4_1 = x1(i)*w41_1 +  x2(i)*w42_1 + b4_1;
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
            w11_1= w11_1 + eta* delta1_1 *x1(i);
            w21_1= w21_1 + eta* delta2_1 *x1(i);
            w31_1= w31_1 + eta* delta3_1 *x1(i);
            w41_1= w41_1 + eta* delta4_1 *x1(i);

            w12_1= w12_1 + eta* delta1_1 *x2(i);
            w22_1= w22_1 + eta* delta2_1 *x2(i);
            w32_1= w32_1 + eta* delta3_1 *x2(i);
            w42_1= w42_1 + eta* delta4_1 *x2(i);

            b1_1 = b1_1 + eta* delta1_1;
            b2_1 = b2_1 + eta* delta2_1;
            b3_1 = b3_1 + eta* delta3_1;
            b4_1 = b4_1 + eta* delta4_1;

        end
    

end




%testing

x1_v = linspace(0.1,1,52);
x2_v = linspace(0.1,1,52);
n = 0;

for k = 1:length(x2_v)
    for i = 1:length(x1_v)
        n = n+1;
        x1_o(n) = x1_v(i);
        x2_o(n) = x2_v(k);

        d_o(n) = (1 + 0.6*sin(2*pi*x1_o(n)) + 0.3*sin(2*pi*x2_o(n)))/2;
    end
end



y_new = zeros(1,length(x1_o));
for i=1:length(x1_o)
    %weighted sum of hidden
    v1_1 = x1_o(i)*w11_1 + x2_o(i)*w12_1 + b1_1;
    v2_1 = x1_o(i)*w21_1 +  x2_o(i)*w22_1 + b2_1;
    v3_1 = x1_o(i)*w31_1 + x2_o(i)*w32_1 +  b3_1;
    v4_1 = x1_o(i)*w41_1 +  x2_o(i)*w42_1 + b4_1;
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

figure;

% Desired surface (training data)
surf(reshape(x1,20,20), reshape(x2,20,20), reshape(d,20,20), ...
    'FaceColor','blue','FaceAlpha',0.5,'EdgeColor','none');

hold on;

% Neural network approximation (testing data)
surf(reshape(x1_o,52,52), reshape(x2_o,52,52), reshape(y_new,52,52), ...
    'FaceColor','red','FaceAlpha',0.5,'EdgeColor','none');

hold off;

title('Desired Surface vs Neural Network Approximation');
xlabel('x1');
ylabel('x2');
zlabel('Output');

legend('Desired Surface','Neural Network Approximation');
grid on;