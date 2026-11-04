
% Input image
filename = 'Varied Military Vehicles 20pct Contrast.png';
I = im2double(im2gray(imread(filename)));

% Downsampling factors
factors = [1 2 3 4 5 6 7 8 9 10 12 14 16 18 ...
           21 24 27 30 35 40 45 50 55 59 70 80 90];

% Original GSD (cm/pixel)
GSD0 = 3.43;
GSD = GSD0 * factors;

[H, W] = size(I);

for k = 1:numel(factors)
    n = factors(k);

    % Gaussian filter: FWHM = n original pixels
    if n == 1
        B = I;
    else
        sigma = n / (2*sqrt(2*log(2)));
        B = imgaussfilt(I, sigma, ...
            'FilterSize', 2*ceil(3*sigma)+1, ...
            'Padding', 'replicate');
    end

    % Common unshifted output grid
    x0 = 1:n:W;
    y0 = 1:n:H;
    [X0, Y0] = meshgrid(x0, y0);

    % Three sampling phases
    for trial = 1:3
        shift = (trial-1)*n/3;

        % Shifted sampling grid, including edge coverage
        x = (1+shift):n:W;
        y = (1+shift):n:H;
        [X, Y] = meshgrid(x, y);

        % Sample at shifted coordinates
        Jshift = interp2(B, X, Y, 'linear');

        % Register back to the original coordinate grid
        if trial == 1
            J = Jshift;
        else
            J = interp2(x, y, Jshift, X0, Y0, ...
                'linear', NaN);

            % Fill boundary pixels using nearest valid samples
            missing = isnan(J);
            if any(missing(:))
                Jnear = interp2(x, y, Jshift, X0, Y0, ...
                    'nearest', NaN);

                % Use nearest boundary pixel for extrapolation
                xClamp = min(max(X0, x(1)), x(end));
                yClamp = min(max(Y0, y(1)), y(end));

                Jedge = interp2(x, y, Jshift, ...
                    xClamp, yClamp, 'nearest');

                J(missing) = Jedge(missing);
            end

        end

        % Save image with GSD and trial number
        gsdStr = sprintf('%#.3gcm', GSD(k));
        gsdStr  = strrep(gsdStr, '.cm', 'cm');
        outname = sprintf( ...
            'Varied Military Vehicles %s %d.png', ...
            gsdStr, trial);

        imwrite(J, outname);
        pause(1.05)
    end
end

% Save GSD values
T = table(factors(:), GSD(:), ...
    'VariableNames', {'DownsampleFactor', 'GSD_cm'});
writetable(T, 'GSD_Values.csv');
