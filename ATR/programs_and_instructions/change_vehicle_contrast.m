% Reduce RGB contrast to 20% of original
inputFile  = 'Varied Military Vehicles Junk Removed.png';
outputFile = 'Varied Military Vehicles 20pct Contrast.png';

I = im2double(imread(inputFile));

% Reduce contrast about the mean of each color channel
J = zeros(size(I));
for c = 1:size(I,3)
    channel = I(:,:,c);
    mu = mean(channel(:));
    J(:,:,c) = mu + 0.2 * (channel - mu);
end

% Save image at original resolution
J = rgb2gray(J);
imwrite(J, outputFile);
