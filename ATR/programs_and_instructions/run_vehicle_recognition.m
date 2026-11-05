
function run_vehicle_recognition(testMode)
% Independent vehicle detection and recognition.
% MATLAB R2024b. No third-party packages required.
%
% Usage:
%   run_vehicle_recognition(true)   % Test first image
%   run_vehicle_recognition(false)  % Process all images
%
% Original images are transmitted unchanged.
% Each image is analyzed independently.
% Results are saved as individual JSON files.
% Existing completed checkpoints are skipped.

if nargin < 1
    testMode = true;
end

%% Configuration

imageDir = 'C:\Users\jpker\Downloads\';

apiKey = getenv('OPENAI_API_KEY');

if isempty(apiKey)
    error('Set the OPENAI_API_KEY environment variable.');
end

model = 'gpt-6-astra';
reasoningEffort = 'medium';

apiUrl = 'https://api.openai.com/v1/responses';

outputDir = fullfile(imageDir,'vehicle_recognition_results');
checkDir = fullfile(outputDir,'results');

if ~exist(checkDir,'dir')
    mkdir(checkDir);
end

%% Locate images

files = dir(fullfile(imageDir, ...
    'Varied Military Vehicles *cm *.png'));

entries = struct( ...
    'name',{}, ...
    'gsd',{}, ...
    'iteration',{});

for k = 1:numel(files)

    tok = regexp(files(k).name, ...
        '^Varied Military Vehicles ([0-9]+(?:\.[0-9]+)?)cm ([1-3])\.png$', ...
        'tokens','once');

    if isempty(tok)
        continue;
    end

    entries(end+1) = struct( ...
        'name',files(k).name, ...
        'gsd',str2double(tok{1}), ...
        'iteration',str2double(tok{2})); %#ok<AGROW>
end

if isempty(entries)
    error('No matching image files found.');
end

[~,order] = sortrows( ...
    [[entries.gsd]' [entries.iteration]']);

entries = entries(order);

if testMode
    % Test all three phase iterations at 72 cm GSD.
    selected = abs([entries.gsd] - 72) < 1e-6 & ...
               ismember([entries.iteration], [1 2 3]);

    entries = entries(selected);

    if numel(entries) ~= 3
        error('Expected three 72 cm images; found %d.', numel(entries));
    end
end

%% Recognition instructions

instructions = strjoin([ ...
    "Analyze the supplied grayscale aerial image independently."; ...
    "Use only information visible in this image."; ...
    "Do not assume any particular number or arrangement of vehicles."; ...
    "Identify every object you believe is a vehicle."; ...
    "Do not count shadows, pavement markings, or unrelated structures."; ...
    "Count closely spaced vehicles separately only when visually distinguishable."; ...
    ""; ...
    "For each vehicle, report:"; ...
    "1. Its center coordinates x,y."; ...
    "2. Detection class: Air, Ground, Water, or Uncertain."; ...
    "3. Recognition class from the following list:"; ...
    "Bomber"; ...
    "Fighter Jet"; ...
    "Helicopter"; ...
    "Patrol Boat"; ...
    "Tank"; ...
    "Armored / Military Vehicle"; ...
    "Missile / Rocket Launcher"; ...
    "Utility Truck"; ...
    "Uncertain"; ...
    ""; ...
    "Classification guidance:"; ...
    "Tank: tracked armored vehicle with an identifiable large-caliber main gun."; ...
    "Armored / Military Vehicle: armored ground vehicle without a clearly identifiable tank main gun."; ...
    "Missile / Rocket Launcher: vehicle carrying identifiable multiple parallel launch tubes."; ...
    "Utility Truck: military transport or logistics vehicle without identifiable heavy weaponry."; ...
    "Truck-and-trailer counting rule:"; ...
    "Treat a truck or tractor with an attached trailer as ONE vehicle."; ...
    "Report ONE detection at the center of the complete assembly."; ...
    "Classify the assembly as Utility Truck."; ...
    "Do not report the truck and trailer separately."; ...
    "Do not count standalone trailers as vehicles."; ...
    "Use Uncertain when the detailed category is not visually supported."; ...
    "Never infer vehicles from expected counts or prior interpretations."; ...
    ""; ...
    "Return ONLY a JSON object with a detections array."; ...
    "Each detection must contain numeric x,y and string detection,recognition."; ...
    "Example: {""detections"":[{""x"":25,""y"":40,""detection"":""Ground"",""recognition"":""Tank""}]}"; ...
    "If there are no vehicles, return {""detections"":[]}."; ...
    "Do not calculate accuracy or compare against ground truth." ...
    ],newline);
%% API options

opts = weboptions( ...
    'MediaType','application/json', ...
    'RequestMethod','post', ...
    'HeaderFields', ...
        {'Authorization',['Bearer ' char(apiKey)]}, ...
    'Timeout',300);

fprintf('Processing %d image(s).\n',numel(entries));

%% Process images

for k = 1:numel(entries)

    e = entries(k);

    [~,stem] = fileparts(e.name);

    checkpoint = fullfile(checkDir,[stem '.json']);

    if isfile(checkpoint)
        fprintf('[%d/%d] SKIP %s\n', ...
            k,numel(entries),e.name);
        continue;
    end

    imagePath = fullfile(imageDir,e.name);

    info = imfinfo(imagePath);

    W = double(info.Width);
    H = double(info.Height);

    fprintf('[%d/%d] %s (%dx%d)\n', ...
        k,numel(entries),e.name,W,H);

    %% Explicit coordinate system

    coordinateInstructions = sprintf([ ...
        'COORDINATE SYSTEM - MANDATORY:\n' ...
        'The original image is exactly %d pixels wide and %d pixels high.\n' ...
        'The upper-left image corner is (0,0).\n' ...
        'The upper-right corner is (%d,0).\n' ...
        'The lower-left corner is (0,%d).\n' ...
        'The lower-right corner is (%d,%d).\n' ...
        'X increases from left to right.\n' ...
        'Y increases from top to bottom.\n' ...
        'Report vehicle centers in ORIGINAL IMAGE PIXELS.\n' ...
        'Do not report normalized coordinates.\n' ...
        'Do not use a 0-1000 coordinate scale.\n' ...
        'Do not use resized-image or display coordinates.\n' ...
        'Use the actual original image width and height when estimating positions.\n' ...
        'Verify that each coordinate corresponds to the vehicle center ' ...
        'in the supplied image before returning JSON.\n'], ...
        W,H,W-1,H-1,W-1,H-1);

    fullInstructions = sprintf('%s\n\n%s', ...
        char(instructions),coordinateInstructions);

    %% Read original PNG bytes without modification

    fid = fopen(imagePath,'rb');

    if fid < 0
        error('Cannot open %s',imagePath);
    end

    bytes = fread(fid,Inf,'*uint8');
    fclose(fid);

    encoded = matlab.net.base64encode(bytes);

    dataUrl = ['data:image/png;base64,' char(encoded)];

    content = { ...
        struct( ...
            'type','input_text', ...
            'text',sprintf( ...
                ['Image filename: %s. ' ...
                 'Original dimensions: %d x %d pixels. ' ...
                 'Analyze this image and report original pixel coordinates.'], ...
                e.name,W,H)), ...
        struct( ...
            'type','input_image', ...
            'image_url',dataUrl, ...
            'detail','high') ...
    };

    request = struct( ...
        'model',model, ...
        'reasoning',struct('effort',reasoningEffort), ...
        'instructions',fullInstructions, ...
        'input',{{struct( ...
            'role','user', ...
            'content',{content})}}, ...
        'max_output_tokens',24000, ...
        'store',false);

    %% API call with retries

    success = false;

    for attempt = 1:3

        try

            response = webwrite(apiUrl,request,opts);

            diagnosticPath = fullfile(outputDir,'last_api_response.json');
            writeTextAtomic(diagnosticPath,jsonencode(response));

            fprintf('API status: %s\n',string(response.status));

            if isfield(response,'incomplete_details') && ...
                    ~isempty(response.incomplete_details)
                disp(response.incomplete_details);
            end

            if isfield(response,'status') && ...
                    ~strcmp(char(response.status),'completed')

                error('API response status: %s', ...
                    char(response.status));
            end

            rawText = extractOutputText(response);

            parsed = jsondecode(stripCodeFence(rawText));

            if ~isstruct(parsed) || ...
                    ~isfield(parsed,'detections')

                error('Missing detections array.');
            end

            dets = normalizeDetections(parsed.detections);

            %% Validate coordinate bounds

            for j = 1:numel(dets)

                if dets(j).x < 0 || dets(j).x > W-1 || ...
                   dets(j).y < 0 || dets(j).y > H-1

                    error( ...
                        'Detection %d outside original image bounds.',j);
                end
            end

            %% Save result

            result = struct( ...
                'filename',e.name, ...
                'gsd_cm',e.gsd, ...
                'iteration',e.iteration, ...
                'width',W, ...
                'height',H, ...
                'model',model, ...
                'reasoning_effort',reasoningEffort, ...
                'prompt_version','explicit-image-pixels', ...
                'coordinate_system','original_image_pixels', ...
                'detections',dets);

            writeTextAtomic(checkpoint,jsonencode(result));

            fprintf('  Saved %d detections.\n',numel(dets));

            success = true;
            break;

        catch ME

            fprintf(2, ...
                '  Attempt %d failed: %s\n', ...
                attempt,ME.message);

            if attempt < 3
                pause(2^attempt);
            end
        end
    end

    if ~success
        fprintf(2,'  FAILED: %s\n',e.name);
    end
end

fprintf('\nFinished. Results: %s\n',checkDir);

end

%% Helper functions

function raw = extractOutputText(response)

parts = strings(0,1);

if isfield(response,'output_text') && ...
        ~isempty(response.output_text)
    raw = char(string(response.output_text));
    return;
end

items = response.output;

% MATLAB jsondecode may return a cell array.
if ~iscell(items)
    items = num2cell(items);
end

for i = 1:numel(items)

    item = items{i};

    if ~strcmp(string(item.type),"message")
        continue;
    end

    contents = item.content;

    if ~iscell(contents)
        contents = num2cell(contents);
    end

    for j = 1:numel(contents)

        c = contents{j};

        if isfield(c,'text') && ~isempty(c.text)
            parts(end+1,1) = string(c.text);
        end
    end
end

if isempty(parts)
    error('API returned no assistant message text.');
end

raw = char(strjoin(parts,newline));

end

function s = stripCodeFence(s)

s = strtrim(char(s));

s = regexprep(s,'^```(?:json)?\s*','');
s = regexprep(s,'\s*```$','');

s = strtrim(s);

end

function dets = normalizeDetections(input)

dets = struct( ...
    'id',{}, ...
    'x',{}, ...
    'y',{}, ...
    'detection',{}, ...
    'recognition',{});

if isempty(input)
    return;
end

if iscell(input)
    input = [input{:}];
end

if ~isstruct(input)
    error('Detections must be a JSON array.');
end

allowedDetection = { ...
    'Air','Ground','Water','Uncertain'};

allowedRecognition = { ...
    'Bomber', ...
    'Fighter Jet', ...
    'Helicopter', ...
    'Patrol Boat', ...
    'Tank', ...
    'Armored / Military Vehicle', ...
    'Missile / Rocket Launcher', ...
    'Utility Truck', ...
    'Uncertain'};

for i = 1:numel(input)

    d = input(i);

    if ~all(isfield(d, ...
            {'x','y','detection','recognition'}))

        error('Detection %d has missing fields.',i);
    end

    if ~isnumeric(d.x) || ~isscalar(d.x) || ...
       ~isfinite(d.x) || ...
       ~isnumeric(d.y) || ~isscalar(d.y) || ...
       ~isfinite(d.y)

        error('Invalid coordinates in detection %d.',i);
    end

    detection = char(string(d.detection));
    recognition = char(string(d.recognition));

    if ~ismember(detection,allowedDetection)
        error('Invalid detection class: %s',detection);
    end

    if ~ismember(recognition,allowedRecognition)
        error('Invalid recognition class: %s',recognition);
    end

    dets(end+1) = struct( ...
        'id',i, ...
        'x',double(d.x), ...
        'y',double(d.y), ...
        'detection',detection, ...
        'recognition',recognition); %#ok<AGROW>
end

end

function writeTextAtomic(path,textValue)

tmp = [path '.tmp'];

fid = fopen(tmp,'w');

if fid < 0
    error('Cannot write %s',tmp);
end

fwrite(fid,char(textValue),'char');
fclose(fid);

[ok,msg] = movefile(tmp,path,'f');

if ~ok
    error('Failed to save result: %s',msg);
end

end
