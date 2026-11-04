
function recover_vehicle_response(imageDir)
% Recover detections from the saved API response without another API call.

if nargin < 1 || isempty(imageDir)
    imageDir = pwd;
end

outDir = fullfile(imageDir, 'vehicle_api_results');
responsePath = fullfile(outDir, 'last_api_response.json');

if ~isfile(responsePath)
    error('Cannot find %s', responsePath);
end

response = jsondecode(fileread(responsePath));
rawText = findDetectionJSON(response);

if isempty(rawText)
    error(['No detections JSON found in saved API response. ' ...
           'No new API request was made.']);
end

parsed = jsondecode(rawText);

if ~isfield(parsed, 'detections')
    error('JSON does not contain detections.');
end

dets = parsed.detections;

if iscell(dets)
    dets = [dets{:}];
end

filename = 'Varied Military Vehicles 3.43cm 1.png';
imagePath = fullfile(imageDir, filename);

if ~isfile(imagePath)
    error('Cannot find image: %s', imagePath);
end

info = imfinfo(imagePath);

record = struct( ...
    'filename', filename, ...
    'gsd_cm', 3.43, ...
    'iteration', 1, ...
    'width', info.Width, ...
    'height', info.Height, ...
    'model', 'gpt-6-astra', ...
    'reasoning_effort', 'high', ...
    'prompt_version', 'vehicle-v1.1', ...
    'detections', dets);

resultsDir = fullfile(outDir, 'results');

if ~exist(resultsDir, 'dir')
    mkdir(resultsDir);
end

[~, stem] = fileparts(filename);
checkpoint = fullfile(resultsDir, [stem '.json']);

fid = fopen(checkpoint, 'w');
if fid < 0
    error('Cannot write checkpoint: %s', checkpoint);
end

fprintf(fid, '%s', jsonencode(record));
fclose(fid);

fprintf('Recovered %d detections without another API call.\n', ...
    numel(dets));
fprintf('Checkpoint: %s\n', checkpoint);

end

function result = findDetectionJSON(value)
% Recursively search structures, cells, and text for detections JSON.

result = '';

if iscell(value)
    for i = 1:numel(value)
        result = findDetectionJSON(value{i});
        if ~isempty(result)
            return;
        end
    end

elseif isstruct(value)
    for k = 1:numel(value)
        fields = fieldnames(value(k));

        % Check text fields first.
        if isfield(value(k), 'text')
            result = findDetectionJSON(value(k).text);
            if ~isempty(result)
                return;
            end
        end

        for i = 1:numel(fields)
            field = fields{i};

            if strcmp(field, 'text')
                continue;
            end

            result = findDetectionJSON(value(k).(field));

            if ~isempty(result)
                return;
            end
        end
    end

elseif ischar(value) || (isstring(value) && isscalar(value))
    candidate = strtrim(char(value));

    candidate = regexprep(candidate, ...
        '^```(?:json)?\s*', '');
    candidate = regexprep(candidate, '\s*```$', '');

    if startsWith(candidate, '{')
        try
            p = jsondecode(candidate);

            if isstruct(p) && isfield(p, 'detections')
                result = candidate;
            end
        catch
            % Not a JSON detections object.
        end
    end
end

end
