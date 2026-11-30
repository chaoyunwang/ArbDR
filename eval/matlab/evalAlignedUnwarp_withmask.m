function [relres_T] = evalAlignedUnwarp_withmask(y, vx, vy,val_mask)
    g = imgradient(y);
    g = g / max(g(:));
    % align
    [T, ~] = alignLD(g, vx, vy);

    [xx, yy] = meshgrid(1 : size(vx, 2), 1 : size(vy, 1));

    vx_T = T(1, 1) .* (xx + vx) + T(3, 1) - xx;
    vy_T = T(2, 2) .* (yy + vy) + T(3, 2) - yy;

    g = imresize(g, size(vx));

    % 根据 T 计算 relres
    vx_T = g .* vx_T;
    vy_T = g .* vy_T;
    t_T  = sqrt(vx_T.^2 + vy_T.^2);
    relres_T  = mean(t_T (val_mask));
end