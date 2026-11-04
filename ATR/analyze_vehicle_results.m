function analyze_vehicle_results(resultsDir)
% Analyze 42 military vehicles across GSDs and three phase iterations.
% Coordinates in JSON must be ORIGINAL IMAGE PIXELS.
% Ground-truth centers/boxes below use a 2000-pixel-wide reference frame.
% Matching uses global minimum-distance assignment with an explicit
% tolerance, rather than greedy ordering of overlapping boxes.
% Ground identification includes a separate count-based diagnostic plot.
% Count-based ratios are NOT detection probabilities and can exceed 1.

close all; clc;
if nargin < 1 || isempty(resultsDir)
    resultsDir = 'C:\Users\jpker\Downloads\Vehicle Recognition 100pct Contrast\vehicle_recognition_results\results';
end

classes = {'Bomber','Fighter Jet','Helicopter','Patrol Boat', ...
    'Tank','Armored / Military Vehicle','Missile / Rocket Launcher', ...
    'Utility Truck'};
G = [
 718 308 400 370 1;
 446 261 160 110 2;
 482 396 160 110 2;
 450 568 210 220 3;
 499 733 210 220 3;
 781 609 210 220 3;
 1541 116 450 160 4;
 1481 416 480 180 4;
 861 917 130 100 5;
 1026 919 130 100 5;
 1197 920 130 100 5;
 1421 1080 120 120 5;
 1505 1105 120 120 5;
 1586 1131 120 120 5;
 1664 1159 120 120 5;
 1737 1174 120 120 5;
 1653 903 100 120 5;
 1756 962 100 120 5;
 1870 1010 100 120 5;
 1248 464 95 130 6;
 1349 517 95 130 6;
 1452 574 95 130 6;
 1083 609 95 130 6;
 1152 638 95 130 6;
 1227 678 95 130 6;
 1295 719 95 130 6;
 1355 757 95 130 6;
 1599 647 95 130 6;
 102 973 145 110 7;
 228 969 120 110 7;
 311 968 120 110 7;
 405 962 120 110 7;
 482 964 120 110 7;
 556 977 120 110 7;
 628 978 120 110 7;
 701 978 120 110 7;
 1682 682 100 120 8;
 1782 736 100 120 8;
 1886 795 100 120 8;
 1476 803 100 120 8;
 1567 862 100 120 8;
 963 1052 200 100 8];
assert(size(G,1)==42);

% Maximum center displacement, relative to the reference object's
% half-width and half-height. 1.0 is the original box boundary;
% 1.6 accommodates systematic offsets without removing distance limits.
matchTolerance = 1.6;

D = dir(fullfile(resultsDir,'*.json'));
records = struct('gsd',{},'iter',{},'det',{},'w',{});
for k = 1:numel(D)
    t = regexp(D(k).name, ...
        '^Varied Military Vehicles ([0-9.]+)cm ([123])\.json$', ...
        'tokens','once');
    if isempty(t), continue; end
    r = jsondecode(fileread(fullfile(resultsDir,D(k).name)));
    if ~isfield(r,'detections') || ~isfield(r,'width')
        warning('Missing detections or width in %s',D(k).name);
        continue;
    end
    det = r.detections;
    if iscell(det), det = [det{:}]; end
    records(end+1) = struct('gsd',str2double(t{1}), ...
        'iter',str2double(t{2}),'det',det,'w',double(r.width)); %#ok<AGROW>
end
if isempty(records), error('No matching JSON files in %s',resultsDir); end
xGSD = unique([records.gsd]);
groups = {'Air','Ground','Water'};
GTgroups = cell(size(G,1),1);
for i=1:size(G,1), GTgroups{i}=broadClass(classes{G(i,5)}); end

for group = 1:3
    for level = 1:2
        pd = nan(size(xGSD)); fa = nan(size(xGSD)); fn = nan(size(xGSD));
        rawGroundRatio = nan(size(xGSD));
        groundUnmatchedRatio = nan(size(xGSD));
        for a = 1:numel(xGSD)
            sub = records([records.gsd]==xGSD(a));
            pdIter = nan(1,3); faIter = nan(1,3); fnIter = nan(1,3);
            rawIter = nan(1,3); unmatchedIter = nan(1,3);
            for z = 1:numel(sub)
                iteration = sub(z).iter;
                scale = sub(z).w/2000; % NO cap at 1
                truth = G;
                truth(:,1:4) = truth(:,1:4)*scale;
                det = sub(z).det;
                if isempty(det)
                    det = struct('x',{},'y',{},'detection',{},'recognition',{});
                end
                matched = matchBoxes(truth,det,matchTolerance);
                inGroup = strcmp(GTgroups,groups{group});
                N = nnz(inGroup); correct = 0;
                debug = abs(xGSD(a)-3.43)<0.01 && group==2 && level==1;
                if debug
                    fprintf('\nGSD %.2f cm | iteration %d | ground identification\n', ...
                        xGSD(a),iteration);
                end
                for i = find(inGroup)'
                    j = matched(i);
                    if j==0
                        if debug
                            fprintf('GT %2d %-27s: UNMATCHED at (%.0f,%.0f)\n', ...
                                i,classes{G(i,5)},truth(i,1),truth(i,2));
                        end
                        continue;
                    end
                    if level==1
                        good = strcmpi(strtrim(char(det(j).detection)),groups{group});
                    else
                        good = strcmpi(strtrim(char(det(j).recognition)),classes{G(i,5)});
                    end
                    correct = correct + double(good);
                    if debug && ~good
                        fprintf('GT %2d %-27s: matched to %s / %s\n', ...
                            i,classes{G(i,5)},char(det(j).detection), ...
                            char(det(j).recognition));
                    end
                end
                if debug
                    fprintf('Correct %d / %d (%.1f%%)\n',correct,N,100*correct/N);
                end
                % False positives are unmatched detections in this broad group.
                assigned = false(1,numel(det));
                assigned(matched(matched>0))=true;
                unmatchedPred = 0;
                for j=1:numel(det)
                    if ~assigned(j) && strcmpi(strtrim(char(det(j).detection)),groups{group})
                        unmatchedPred=unmatchedPred+1;
                    end
                end
                pdIter(iteration)=correct/N;
                faIter(iteration)=unmatchedPred/N;
                fnIter(iteration)=(N-nnz(matched(inGroup)>0))/N;
                if group==2 && level==1
                    isGroundPred = false(1,numel(det));
                    for j=1:numel(det)
                        isGroundPred(j) = strcmpi(strtrim(char(det(j).detection)),'Ground');
                    end
                    rawIter(iteration) = nnz(isGroundPred)/N;
                    unmatchedIter(iteration) = nnz(isGroundPred & ~assigned)/N;
                end
            end
            pd(a)=mean(pdIter,'omitnan');
            fa(a)=mean(faIter,'omitnan');
            fn(a)=mean(fnIter,'omitnan');
            if group==2 && level==1
                rawGroundRatio(a)=mean(rawIter,'omitnan');
                groundUnmatchedRatio(a)=mean(unmatchedIter,'omitnan');
            end
        end
        figure('Name',[groups{group} ' ' levelName(level)], ...
            'Color','w','Position',[150 100 1050 800]);
        tiledlayout(2,1,'TileSpacing','compact','Padding','compact');
        nexttile;
        plot(xGSD,pd,'-','LineWidth',2.5); hold on;
        for threshold=[.9 .5]
            xp=firstCrossing(xGSD,pd,threshold);
            if ~isnan(xp)
                text(xp,threshold,sprintf('  %.0f%%: %d cm',100*threshold,round(xp)), ...    
                    'Color',[0 .447 .741],'VerticalAlignment','middle', ...
                    'BackgroundColor',[1 1 1 0.7], ...
                    'FontSize',14);
                plot(xp,threshold,'o','MarkerSize',10, ...
                    'MarkerEdgeColor',[0 .447 .741], ...
                    'LineWidth',2,'HandleVisibility','off');
            end
        end
        ylabel('Pd','FontSize',18);
        ttl = [groups{group} ' - ' levelName(level)];
        title(ttl,'FontSize',21);
        set(gca,'FontSize',16); ylim([0 1.05]);
        xlim([min(xGSD),max(xGSD)]); grid on;
        nexttile;
        plot(xGSD,fa,'-','Color',[0.85 0.1 0.1],'LineWidth',2.5);
        % hold on;
        % plot(xGSD,fn,'-','Color',[0 0.35 0.75],'LineWidth',2.5);
        % hold off;
        xlabel('GSD (cm/pixel)','FontSize',18);
        ylabel('Pfa','FontSize',18); % ylabel('Errors per Vehicle','FontSize',18);
        % legend({'False positives','False negatives'},'Location','best');
        set(gca,'FontSize',16);
        xlim([min(xGSD),max(xGSD)]);
        ymax=max([fa(:);fn(:)],[],'omitnan');
        if isempty(ymax) || isnan(ymax), ymax=0; end
        ylim([0 max(.1,1.1*ymax)]); grid on;
        fprintf('%s %s: Pd90=%.3g cm, Pd50=%.3g cm\n', ...
            groups{group},levelName(level), ...
            firstCrossing(xGSD,pd,.9),firstCrossing(xGSD,pd,.5));
        saveas(gcf,[resultsDir(1:end-7),ttl,'.png'])
        if group==2 && level==1
            % Diagnostic: compare total Ground-classified detections with
            % spatially matched, correctly classified Ground vehicles.
            % Raw count ratio is not Pd and may exceed 100% due to FP.
            figure('Name','Ground Identification - Count vs Matching Diagnostic', ...
                'Color','w','Position',[180 130 1100 650]);
            plot(xGSD,pd,'-o','LineWidth',2,'MarkerSize',4); hold on;
            plot(xGSD,rawGroundRatio,'-s','LineWidth',2,'MarkerSize',4);
            plot(xGSD,groundUnmatchedRatio,'--','LineWidth',1.5);
            yline(1,':','34 ground-truth vehicles','LineWidth',1);
            xlabel('GSD (cm/pixel)','FontSize',16);
            ylabel('Count / 34 ground-truth vehicles','FontSize',16);
            ttl = 'Ground Identification - Classification Count vs Spatial Matching';
            title(ttl, 'FontSize',18);
            legend({'Spatially matched Ground Pd', ...
                'All detections classified Ground / 34', ...
                'Unmatched Ground detections / 34', ...
                'Ground-truth count'},'Location','best');
            set(gca,'FontSize',13);
            xlim([min(xGSD),max(xGSD)]); grid on;
            fprintf('Ground diagnostic: count-based ratio plotted separately (not Pd).\n');
            saveas(gcf,[resultsDir(1:end-7),ttl,'.png'])
        end
    end
end
end

function matched=matchBoxes(G,det,tolerance)
% Global one-to-one minimum-distance assignment, with dummy unmatched
% columns. Uses matchpairs if available; otherwise an exact Hungarian
% implementation included below (no toolbox required).
n=size(G,1); m=numel(det);
matched=zeros(n,1);
if m==0, return; end
C=inf(n,m);
for i=1:n
    for j=1:m
        dx=(double(det(j).x)-G(i,1))/(G(i,3)/2);
        dy=(double(det(j).y)-G(i,2))/(G(i,4)/2);
        if abs(dx)<=tolerance && abs(dy)<=tolerance
            C(i,j)=hypot(dx,dy);
        end
    end
end
% Prioritize maximizing matches, then minimize displacement.
penalty=1e4;
A=[C, penalty*ones(n,n)];
A(~isfinite(A))=1e7;
assign=hungarianRect(A);
for i=1:n
    j=assign(i);
    if j>=1 && j<=m && isfinite(C(i,j)), matched(i)=j; end
end
end

function assignment=hungarianRect(C)
% Rectangular Hungarian algorithm: n rows <= m columns.
[n,m]=size(C);
u=zeros(n+1,1); v=zeros(m+1,1);
p=zeros(m+1,1); way=zeros(m+1,1);
for i=1:n
    p(1)=i;
    j0=1;
    minv=inf(m+1,1);
    used=false(m+1,1);
    while true
        used(j0)=true;
        i0=p(j0);
        delta=inf; j1=0;
        for j=2:m+1
            if ~used(j)
                cur=C(i0,j-1)-u(i0)-v(j);
                if cur<minv(j), minv(j)=cur; way(j)=j0; end
                if minv(j)<delta, delta=minv(j); j1=j; end
            end
        end
        for j=1:m+1
            if used(j)
                if p(j)>0, u(p(j))=u(p(j))+delta; end
                v(j)=v(j)-delta;
            else
                minv(j)=minv(j)-delta;
            end
        end
        j0=j1;
        if p(j0)==0, break; end
    end
    while true
        j1=way(j0);
        p(j0)=p(j1);
        j0=j1;
        if j0==1, break; end
    end
end
assignment=zeros(n,1);
for j=2:m+1
    if p(j)>0, assignment(p(j))=j-1; end
end
end

function c=broadClass(label)
if any(strcmp(label,{'Bomber','Fighter Jet','Helicopter'}))
    c='Air';
elseif strcmp(label,'Patrol Boat')
    c='Water';
else
    c='Ground';
end
end

function s=levelName(level)
if level==1, s='Identification'; else, s='Recognition'; end
end

function xc=firstCrossing(x,y,threshold)
xc=NaN;
for k=1:numel(x)-1
    if ~isfinite(y(k)) || ~isfinite(y(k+1)), continue; end
    if y(k)>=threshold && y(k+1)<threshold
        xc=x(k)+(threshold-y(k))*(x(k+1)-x(k))/(y(k+1)-y(k));
        return;
    end
end
end
